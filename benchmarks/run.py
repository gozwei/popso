#!/usr/bin/env python3
"""Benchmark runner for our MILP solver.

Runs  <solver> <model.mps> --sol <out.sol> --time-limit <s> --threads <n>
on each instance, parses the .sol file, independently VERIFIES the solution
(bounds, integrality, constraints, objective recomputation; own Python MPS
reader) and compares status/objective with the reference results.

    .venv/bin/python benchmarks/run.py --solver build/popso
    .venv/bin/python benchmarks/run.py --solver build/popso --sizes tiny,small -t 10
    .venv/bin/python benchmarks/run.py --solver build/popso 'benchmarks/instances/tsp_*'
    .venv/bin/python benchmarks/run.py --solver build/popso --miplib -t 300
    .venv/bin/python benchmarks/run.py --solver build/popso --set miplib_wide -t 120 --threads 4

Wrong answers (infeasible solution, wrong status, objective mismatch vs the
reference) are reported loudly and make the exit code 1; so is a run that dies (class CRASH: a signal, or an
exit code the solver does not document, lib/proc.py crash_of), which is never counted as unsolved. The
summary's "errors" includes the crashes, and "CRASH n" follows WRONG. Every solver run has MILP_CRASH_TRACE=1 in
its environment unless the caller sets it (T-0630): popso then writes the crashing thread's stack into its log, and
the CRASH record gets the frames resolved ("crash_frames"; the message names the innermost function).

Each result has a verdict: right, in band or WRONG, with a "why" (lib/verdict.py has the rule). In band: better than
the reference with a point that is feasible within 1e-6, the integers exact; it is no WRONG (an OPTIMAL one is class
ok, so solved), the summary counts it ("WRONG n, in band m") and names it. The bound that the run reports is judged
with it, whatever its status; an OPTIMAL whose own bound leaves the requested gap open is WRONG, or right and named
"gap open" (record field gap_open) where the reference proves its answer. A run that left nothing to judge (no .sol,
values that are not finite, a verifier that failed) is class error: in the summary's "errors", and the exit code 1
with --strict; in ab.py it makes the pair invalid. A NUMERIC run whose point misses the model is unsolved and named
"numeric point off" (record field numeric_point_off): the status vouches for no answer. At any other status it is WRONG.

    .venv/bin/python benchmarks/run.py --judge x.sol benchmarks/miplib/x.mps.gz      # the verdict on a kept .sol
    .venv/bin/python benchmarks/run.py --judge x.sol --bound 4.2 benchmarks/miplib/x.mps.gz      # and on its bound

Writes benchmarks/results/<timestamp>-<pid>_<git-sha>.json and .csv.  While running,
every finished instance is appended to <timestamp>-<pid>_<git-sha>.jsonl (removed once
the .json is written), so an interrupted run loses at most the instance in
progress and can be continued with  --resume <that .jsonl>  (same command line).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import json
import math
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parent
sys.path.insert(0, str(BENCH))

from lib import mps  # noqa: E402
from lib.proc import children_cpu, crash_of, kill_all, run_capped  # noqa: E402
from lib import crash_trace  # noqa: E402
from lib import localcap  # noqa: E402
from lib import primal  # noqa: E402
from lib.solu import apply_corrections  # noqa: E402
import slots  # noqa: E402
from lib.solfile import (INF_OR_UNBD, INFEASIBLE, NO_CLAIM, NUMERIC, OPTIMAL, TIMELIMIT,  # noqa: E402
                         UNBOUNDED, read_sol)
from lib.verdict import (IN_BAND, JUDGE, RIGHT, TOLERANCE_POINT, band_check, better, bound_beyond,  # noqa: E402
                         gap_open, in_band)

SIZE_ORDER = ["tiny", "small", "medium", "large", "hard", "xhard"]

# result classes
OK = "ok"                  # correct and solved (proven status matches reference)
UNSOLVED = "unsolved"      # time limit / no proof, but nothing wrong detected
WRONG = "WRONG"            # wrong answer -> loud failure
ERROR = "error"            # crash, missing/garbled .sol file, killed after time limit
NOREF = "noref"            # solved, solution verified, but no reference to compare with
MEMLIMIT = "memlimit"      # solver stopped at (MEMORY_LIMIT) or was killed above the memory cap
CRASH = "CRASH"            # the solver died (a signal, an undocumented exit code) -> loud failure, like WRONG


def sgm(times, shift=1.0):
    if not times:
        return None
    return math.exp(sum(math.log(t + shift) for t in times) / len(times)) - shift


def cpu_model():
    """The processor's model (no host name), None when the system does not tell. Times compare on one kind of machine
    only (ab.py --pool), and two Macs can differ in nothing else that is recorded."""
    try:
        if sys.platform == "darwin":
            return subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True).stdout.strip() or None
        if sys.platform.startswith("linux"):
            m = re.search(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(errors="replace"), re.M)
            return m.group(1).strip() if m else None
        return platform.processor() or None
    except OSError:
        return None


def git_sha():
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                             capture_output=True, text=True).stdout.strip() or "nogit"
        if sha == "nogit":  # a source tree without its repository (git archive: the cluster nodes)
            return sha
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "src", "apps", "CMakeLists.txt"],
                               cwd=REPO, stderr=subprocess.DEVNULL).returncode != 0
        return sha + ("-dirty" if dirty else "")
    except OSError:
        return "nogit"


def inst_name(path: Path):
    n = path.name
    for ext in (".mps.gz", ".mps"):
        if n.endswith(ext):
            return n[: -len(ext)]
    return path.stem


def expand(patterns):
    files = []
    for p in patterns:
        pp = Path(p)
        if pp.is_dir():
            # x.mps and x.mps.gz in one directory: the instance runs once (from x.mps)
            plain = sorted(pp.glob("*.mps"))
            names = {inst_name(f) for f in plain}
            files += plain + [f for f in sorted(pp.glob("*.mps.gz")) if inst_name(f) not in names]
        else:
            files += [Path(f) for f in sorted(glob.glob(p))]
    seen, out = set(), []
    for f in files:
        r = f.resolve()
        if r not in seen:
            seen.add(r)
            out.append(f)
    return out


def repo_rel(path) -> str:
    """Path relative to the repository root; absolute only where no relative one exists (Windows, another drive)."""
    p = Path(os.path.abspath(path))
    for cand in (p, p.resolve()):
        if cand.is_relative_to(REPO):
            return cand.relative_to(REPO).as_posix()
    try:
        return os.path.relpath(p, REPO)
    except ValueError:
        return str(p)


def _shown(path) -> str:
    """Path for messages: repository-relative inside the repo, absolute outside."""
    r = repo_rel(path)
    return str(Path(path).resolve()) if r.startswith("..") else r


def _strip_repo(s: str) -> str:
    """Drop the local repository prefix from paths inside a command string."""
    return s.replace(str(REPO) + os.sep, "")


def read_set(spec):
    """Instance list file -> [Path]; `spec` is a file or a name in benchmarks/sets/."""
    p = Path(spec)
    if not p.exists():
        p = BENCH / "sets" / (spec if spec.endswith(".txt") else spec + ".txt")
    out = []
    for ln in p.read_text().splitlines():
        ln = ln.split("#", 1)[0].strip()
        if ln:
            q = Path(ln)
            out.append(q if q.is_absolute() else REPO / q)
    return out


def _compatible(solver_status, consensus_status):
    if solver_status in (consensus_status, TIMELIMIT):
        return True
    return solver_status == INF_OR_UNBD and consensus_status in (INFEASIBLE, UNBOUNDED)


def load_references(ref_path, solu_path):
    refs = {}
    d_ref = {"instances": {}}
    if ref_path and Path(ref_path).exists():
        d = d_ref = json.loads(Path(ref_path).read_text())
        for n, e in d["instances"].items():
            refs[n] = {
                "status": e["status"], "objective": e["objective"], "bound": e.get("bound"),
                "opt_tol": e.get("opt_tol"),
                "source": "reference",
                # a reference solver whose status contradicts the consensus counts as unsolved; the MIQP
                # references from a Python branch-and-bound on HiGHS QP relaxations are not HiGHS's times
                "times": {s: (r.get("time"), r.get("status") if _compatible(r.get("status"), e["status"])
                              else "wrong") for s, r in e.get("solvers", {}).items()
                          if r.get("raw_status") != "python-bnb"},
            }
    if solu_path and Path(solu_path).exists():
        d = json.loads(Path(solu_path).read_text())
        apply_corrections(d["instances"])  # benchmarks/miplib/solu_corrections.txt (e.g. binkar10_1)
        for n, e in d["instances"].items():
            if n in refs:
                # MIPLIB instance with reference solves in solutions.json: the official
                # .solu status/value wins (over time limits, and over a reference solver
                # whose "optimum" contradicts it, e.g. HiGHS on binkar10_1, which then
                # counts as unsolved).
                if e["status"] in (OPTIMAL, INFEASIBLE):
                    z = e.get("objective")
                    for s, r in d_ref["instances"][n].get("solvers", {}).items():
                        bad = (r.get("status") in (OPTIMAL, INFEASIBLE) and r.get("status") != e["status"]) or (
                            e["status"] == OPTIMAL and r.get("status") == OPTIMAL and
                            abs(r["objective"] - z) > 1e-6 * max(1.0, abs(z)))
                        sense = -1 if d_ref["instances"][n].get("sense") == "max" else 1
                        if bad and r.get("status") == e["status"] and in_band(
                                sense, r["objective"], z, 1e-6, (r.get("verify") or {}).get("band")):
                            bad = False  # as popso's answers are judged (lib/verdict.py)
                            refs[n].setdefault("in_band", []).append(s)
                        if bad and s in refs[n]["times"]:
                            refs[n]["times"][s] = (refs[n]["times"][s][0], "wrong")
                        elif not bad and r.get("status") == e["status"] and s in refs[n]["times"]:
                            # agrees with the official value (e.g. the only solver that proved
                            # it, while the solutions.json consensus is a time limit)
                            refs[n]["times"][s] = (refs[n]["times"][s][0], r["status"])
                    refs[n].update({"status": e["status"], "objective": z, "bound": z, "source": "reference+miplib"})
                elif e.get("objective") is not None and refs[n]["status"] != OPTIMAL:
                    # MIPLIB best known value (not proven): keep the reference status/bound,
                    # but use the better of the reference incumbent and the best known value
                    z, rz = e["objective"], refs[n]["objective"]
                    sense = -1 if d_ref["instances"][n].get("sense") == "max" else 1
                    if rz is None or sense * (rz - z) > 0:
                        refs[n].update({"objective": z, "source": "reference+miplib"})
            else:
                refs[n] = {"status": e["status"], "objective": e.get("objective"),
                           "bound": None, "source": "miplib", "times": {}}
            if e.get("highs") and "highs" not in refs[n]["times"]:
                # selection-run time (1 thread); solutions.json times take precedence
                refs[n]["times"]["highs"] = (e["highs"].get("time"), e["highs"].get("status"))
    return refs


REF_SOLVERS = ("highs", "scip")


def classify(sense, v, sol, ref, args, band=None, dual=None):
    """Return (class, message, details).  `v` is the mps.Verification of sol.values
    (None when the .sol has no values), `sense` the model's objective sense, `band` the point's
    lib/verdict.py band_check, `dual` the reported bound (log_dual; None: not reported). details has the
    "verdict" (right, in band, WRONG; none for a run without an answer) and the "why" of one not right;
    "numeric_point_off" (the miss, where, the point's objective) on a NUMERIC run whose point misses the model."""
    details = {}
    cls, msg, _ = _classify(sense, v, sol, ref, args, band, details)
    off = details.get("numeric_point_off")
    if dual is not None and cls in (OK, NOREF, UNSOLVED):
        bad = judge_dual(sense, v.objective if v and not off else None, sol, ref, args, dual)
        if bad and bad[1] == "gap" and cls == OK and math.isfinite(dual[0]):
            # The answer is the proven optimum: right, only the run's own bound does not show it. The solver documents
            # two ways there, a re-solve at a tight tolerance after the search has closed its gap: postsolve's
            # (postsolve.cpp, binkar10_1) and the final polish's (T-0153). Named, not WRONG.
            details["gap_open"] = abs(v.objective - dual[0]) / max(1.0, abs(v.objective))
            msg = "; ".join(filter(None, ("gap open: " + bad[2], msg)))
        elif bad:
            cls, details["why"], msg = bad
            details.pop("verdict", None)
    if cls == WRONG:
        if details.pop("verdict", None) == IN_BAND:  # its point is in band, but the status it claims is not
            details["why"] = "lost"
        details["verdict"] = WRONG
        details.setdefault("why", "lost")
    elif cls == ERROR:
        details.pop("verdict", None)
        details.pop("why", None)
    elif cls in (OK, NOREF):
        details.setdefault("verdict", RIGHT)
    if details.get("verdict") == IN_BAND and not msg.startswith("in band"):
        msg = details["band"] + ("; " + msg if msg else "")
    details.pop("band", None)
    if off:
        msg += f"; numeric point off: {off['where']}"
        if cls != UNSOLVED:  # the bound is WRONG or no number: counted there
            del details["numeric_point_off"]
    return cls, msg, details


def judge_dual(sense, obj, sol, ref, args, dual):
    """The reported bound of an answer with nothing else wrong, at every status (a run that stopped at its limit claims
    its bound too): (class, why, message) when it is no bound, else None. It is held against the verified point's
    objective, against the reference's (someone's solution), and on OPTIMAL the gap to the point against the one asked
    (classify excuses that one where the reference proves the answer)."""
    bound, several = dual
    if math.isnan(bound):
        return ERROR, None, "the reported bound is not a number"
    tol = max(args.opt_tol, (ref or {}).get("opt_tol") or 0.0)
    rz = ref["objective"] if ref else None
    for z, whose in ((obj, "the verified solution's objective"), (rz, "the reference solution's objective")):
        if z is not None and bound_beyond(sense, bound, z, tol if z is rz else args.opt_tol):
            return WRONG, "bound", f"reported bound {bound} is beyond {whose} {z}"
    # Several objectives: the first one's distance to its bound is the room the later stages used, no open gap.
    if sol.status == OPTIMAL and obj is not None and args.gap is not None and not several:
        gap = max(args.gap, tol if tol > args.opt_tol else 0.0)  # a reference's wider tolerance (its notes say why)
        if gap_open(bound, obj, gap):
            return WRONG, "gap", f"claimed optimal {obj} with the reported bound at {bound}: the gap {gap:g} is open"
    return None


def _classify(sense, v, sol, ref, args, band, details):
    def beyond(obj, rz, tol, what):
        """An answer better than what is proven possible: None when it is in band, else the WRONG message."""
        b = band
        if in_band(sense, obj, rz, tol, b):
            details.update(verdict=IN_BAND, why=TOLERANCE_POINT,
                           band=f"in band: verified solution {obj} better than {what} {rz}, feasible within 1e-6")
            return None
        details["why"] = "beyond-band"
        return (f"verified solution {obj} BETTER than {what} {rz} (reference wrong?)"
                + (f"; not in band: {b['why'] or 'its point is worse with the integers exact'}" if b else ""))

    st = sol.status
    if sol.errors:
        return ERROR, "malformed .sol: " + "; ".join(sol.errors[:3]), details
    has_values = bool(sol.values)
    if has_values:
        details["verify"] = v.to_dict()
        if v.nonfinite:
            return ERROR, f"{v.nonfinite} is not finite", details
        if st == NUMERIC and not v.feasible:
            # NUMERIC vouches for no answer: the point is a hint (MILP_HOLDS_EXACT=2 returns one that postsolve refused
            # on purpose). Judged as a NUMERIC run without a point, and named (T-0710); one that holds is judged below.
            details["numeric_point_off"] = {"miss": max(v.abs_viol, v.max_int_viol, v.quad_viol), "where": v.worst,
                                            "objective": v.objective}
            has_values = False
        else:
            details["objective_recomputed"] = v.objective
    if has_values:
        if not v.feasible:
            details["why"] = "infeasible-point"
            return WRONG, f"solution infeasible: {v.worst}", details
        if v.missing:
            details["missing_vars"] = v.missing
        if sol.objective is not None and abs(sol.objective - v.objective) > args.opt_tol * max(1.0, abs(v.objective)):
            details["why"] = "misprint"
            return WRONG, (f"reported objective {sol.objective} != recomputed {v.objective}"), details
        obj = v.objective
    else:
        obj = None
    if st == OPTIMAL and not has_values:
        details["why"] = "no-point"
        return WRONG, "status OPTIMAL but no solution values", details

    if ref is None:
        if st in (OPTIMAL,):
            return NOREF, "no reference (solution verified)", details
        return UNSOLVED if st in NO_CLAIM else NOREF, f"no reference, status {sol.raw_status or st}", details

    rst, rz = ref["status"], ref["objective"]
    # A reference may widen the tolerance where the optimum depends on the feasibility tolerance itself (its notes
    # say why: e.g. cones of radius 7e-4, where an absolute 1e-6 is worth 1.7% of the objective).
    tol = max(args.opt_tol, ref.get("opt_tol") or 0.0)
    if rst == OPTIMAL and rz is not None:
        if obj is not None:
            details["gap_to_ref"] = abs(obj - rz) / max(1.0, abs(rz))
            if better(sense, obj, rz, tol):
                msg = beyond(obj, rz, tol, "reference optimum")
                if msg:
                    return WRONG, msg, details
        if st == OPTIMAL:
            if better(sense, rz, obj, tol):
                return WRONG, f"claimed optimal {obj} but reference optimum is {rz}", details
            return OK, "", details
        if st in (INFEASIBLE, UNBOUNDED, INF_OR_UNBD):
            return WRONG, f"claimed {st} but reference optimum is {rz}", details
        return UNSOLVED, f"status {sol.raw_status or st}", details
    if rst == INFEASIBLE:
        if obj is not None:
            details["why"] = "not-infeasible"
            return WRONG, (f"verified feasible solution ({obj}) but the reference says infeasible "
                           f"(reference wrong, or the solution exploits the tolerances?)"), details
        if st in (INFEASIBLE, INF_OR_UNBD):
            return OK, "", details
        if st in (OPTIMAL, UNBOUNDED):
            return WRONG, f"claimed {st} but reference says infeasible", details
        return UNSOLVED, f"status {sol.raw_status or st}", details
    if rst == UNBOUNDED:
        if st in (UNBOUNDED, INF_OR_UNBD):
            return OK, "", details
        if st in (OPTIMAL, INFEASIBLE):
            return WRONG, f"claimed {st} but reference says unbounded", details
        return UNSOLVED, f"status {sol.raw_status or st}", details
    # reference has no proven status (time limit / MIPLIB best known only): a verified
    # objective better than the best known one is fine (only a proven dual bound can refute it)
    rb = ref.get("bound")
    if obj is not None and rb is not None and better(sense, obj, rb, tol):
        msg = beyond(obj, rb, tol, "reference dual bound")
        if msg:
            return WRONG, msg, details
    if obj is not None and rz is not None and better(sense, obj, rz, tol):
        details["improves_best_known"] = True
    if st == OPTIMAL:
        if rz is not None and better(sense, rz, obj, tol):
            return WRONG, f"claimed optimal {obj} but a better solution {rz} is known", details
        return NOREF, "optimal claimed; reference optimum unknown (consistent with known bounds)", details
    if st in (INFEASIBLE, UNBOUNDED) and rz is not None:
        return WRONG, f"claimed {st} but a feasible solution ({rz}) is known", details
    return UNSOLVED, f"status {sol.raw_status or st}", details


def verify_worker(argv):
    """`run.py --verify-worker MPS SOL FEASTOL INTTOL CHECK`: read the model (and verify
    the .sol when CHECK is 1: mps.verify and lib/verdict.py's band_check) in a separate, memory-capped process; prints
    one JSON line."""
    path, sol_path, feastol, inttol, check = argv
    try:
        model = mps.read_mps(path)
    except mps.MPSError as e:
        print(json.dumps({"error": f"cannot read MPS: {e}"}))
        return 0
    v = band = None
    if check == "1":
        values = read_sol(sol_path).values
        v = mps.verify(model, values, float(feastol), float(inttol))
        band = band_check(model, values) if not v.nonfinite else None
        v = v.to_dict()
    print(json.dumps({"sense": model.sense, "verify": v, "band": band}))
    return 0


def verify_capped(path, sol_path, check, args, tmpdir):
    """Run verify_worker under the RSS watchdog (--verify-mem-limit): the pure-Python
    model of a large MIPLIB instance takes several GB.  Returns (sense, Verification
    or None, its band_check or None, error message or None)."""
    out_path = tmpdir / f"{inst_name(path)}.verify"
    cmd = [sys.executable, str(Path(__file__).resolve()), "--verify-worker", str(path), str(sol_path),
           repr(args.feas_tol), repr(args.int_tol), "1" if check else "0"]
    with open(out_path, "w+") as out:
        rc, reason, wall, peak = run_capped(cmd, args.verify_timeout, args.verify_mem_limit or None,
                                            stdout=out, stderr=subprocess.STDOUT)
        out.seek(0)
        text = out.read()
    out_path.unlink()
    if reason == "memlimit":
        return None, None, None, f"killed above {args.verify_mem_limit} MB (raise --verify-mem-limit)"
    if reason == "timeout":
        return None, None, None, f"killed after {wall:.0f} s (raise --verify-timeout)"
    lines = [ln for ln in text.splitlines() if ln.startswith("{")]
    if rc != 0 or not lines:
        return None, None, None, f"crashed (exit {rc}): {text[-300:]}"
    d = json.loads(lines[-1])
    if "error" in d:
        return None, None, None, d["error"]
    return d["sense"], (mps.Verification(**d["verify"]) if d["verify"] else None), d["band"], None


def judge_sol(path, sol_path, sol, ref, args, tmpdir, dual=None):
    """The verdict on a .sol (read: sol) of the model, and on the bound reported with it: classify's (class, message,
    details)."""
    sense, v, band, verr = verify_capped(path, sol_path, bool(sol.values) and not sol.errors, args, tmpdir)
    if verr:
        return ERROR, f"verifier: {verr}", {}
    cls, msg, details = classify(sense, v, sol, ref, args, band, dual)
    if band is not None:
        details["band"] = {"ok": band["ok"], "why": band["why"]}
    return cls, msg, details


def log_dual(log_path):
    """The dual bound of popso's "Bound: <value>" summary line (the last one; nan for one that is no number) and whether
    the model has several objectives (an "Objective 1 (...)" line), None without such a line."""
    try:
        text = log_path.read_text(errors="replace")
    except OSError:
        return None
    found = re.findall(r"^Bound: (\S+)$", text, re.M)
    if not found:
        return None
    try:
        b = float(found[-1])
    except ValueError:
        b = math.nan
    return b, bool(re.search(r"^Objective 1 \(", text, re.M))


def log_stats(log_path):
    """Search statistics from popso's log at verbosity 2 (counters_flag; {} without a log). Read for every status, also
    at a limit or with a failed check, so that ab.py --det can compare the arms' counts of every run that printed them.
    "Verbosity 1" in the comments below is the level of a line in the sources: since T-1344 verbosity 2 prints the lines
    of levels 1 and 2, and verbosity 1 the short log for a user."""
    try:
        text = log_path.read_text(errors="replace")
    except OSError:
        return {}
    rec = {}
    m = re.search(r"^Nodes: (\d+)$", text, re.M)
    if m:
        rec["nodes"] = int(m.group(1))
    m = re.search(r"^LP iterations: (\d+)$", text, re.M)
    if m:
        rec["lp_iterations"] = int(m.group(1))
    m = re.search(r"^Work: (\d+)$", text, re.M)
    if m:  # the solve's work count (deterministic mode: a function of the computation only; --work-limit)
        rec["work"] = int(m.group(1))
    # Where a deterministic run's path is fixed before the tree: the first presolve's model size and the first root
    # bound (ab.py --det: where two arms part, also when both stop at the time limit).
    m = re.search(r"^Presolve: .* -> (\d+) rows, (\d+) cols, (\d+) nnz", text, re.M)
    if m:
        rec["presolved"] = [int(m.group(k)) for k in (1, 2, 3)]
    m = re.search(r"^ROOTSTAT bound=(\S+)", text, re.M)
    if m:
        rec["root_bound"] = m.group(1)  # as printed (%.12g): compared, not computed with
    if "postsolved solution violates the original problem" in text:
        # The solver's own check caught a wrong presolved point and solved again without presolve: the
        # answer is right, a presolve reduction was not (the summary line counts these).
        rec["presolve_fallback"] = True
    n = len(re.findall(r"^Polish refusal on the presolved search \(MILP_POLISH_RESOLVE\)", text, re.M))
    if n:
        # MILP_POLISH_RESOLVE=1 (T-0358): the final polish refused the exact point of the presolved search's answer and
        # the solver solved again without presolve (with what was left of the limits); polish_resolve_kept: re-solves
        # that did not end OPTIMAL, where the presolved answer was kept.
        rec["polish_resolve"] = n
        rec["polish_resolve_kept"] = len(re.findall(r"^Polish refusal re-solve: .* is kept", text, re.M))
    if re.search(r"^Memory limit by resident size", text, re.M):
        # Deterministic mode stopped by the resident-size safety net (not by its counted memory): where it stopped
        # depends on the machine (ab.py --det: a machine case).
        rec["mem_net"] = True
    m = re.search(r"^Restarts: (\d+) root, (\d+) in-tree$", text, re.M)
    if m:
        rec["restarts"], rec["tree_restarts"] = int(m.group(1)), int(m.group(2))
    ms = re.findall(r"^Node time: ([\d.]+) thread-seconds:.* sub-MIPs ([\d.]+)%", text, re.M)
    if ms:  # the tree's thread-seconds and the seconds in tree sub-MIPs (per search: the restarts' summed; T-0404).
        # Deterministic mode runs its sub-MIPs as jobs beside the tree, which this share does not see: sub_iters below
        rec["node_time"] = sum(float(t) for t, _ in ms)
        rec["sub_time"] = sum(float(t) * float(p) / 100.0 for t, p in ms)
    ms = re.findall(r"^Heuristics: .*; (\d+) sub-MIPs \((\d+) improved\), (\d+) LP iterations", text, re.M)
    if ms:  # tree sub-MIP attempts, those that improved the incumbent, their LP iterations (per search, summed)
        for k, key in enumerate(("sub_mips", "sub_wins", "sub_iters")):
            rec[key] = sum(int(m[k]) for m in ms)
    ms = re.findall(r"^Sub-MIP back-off \(MILP_LNS_BACKOFF\): (\d+) turns skipped", text, re.M)
    if ms:  # T-0404: tree sub-MIP turns the back-off skipped (per search, summed)
        rec["lns_skipped"] = sum(int(m) for m in ms)
    m = re.search(r"^Safe dual bounds: (\d+) LPs checked, (\d+) below", text, re.M)
    if m:  # printed at verbosity 1 when a safe bound was below its LP objective
        rec["safe_checks"], rec["safe_below"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"^Farkas proofs: (\d+) infeasible LPs checked, (\d+) failed, (\d+) passed", text, re.M)
    if m:  # printed at verbosity 1 when a ray failed its check (or passed only after a refactorization)
        rec["farkas_checks"], rec["farkas_failed"], rec["farkas_retried"] = (int(m.group(k)) for k in (1, 2, 3))
    ms = re.findall(r"^Farkas within tolerance: (\d+) infeasible LPs examined, (\d+) proved nothing within the primal "
                    r"tolerance, (\d+) nodes closed on them(?:, (\d+) strong-branching children; (\d+) re-solved, "
                    r"(\d+) optimal, (\d+) pivots)?(?:, (\d+) refused[^,;]*)?(?:, (\d+) closed on the ray's "
                    r"error-free margin)?(?:, (\d+) widened by the model's tolerance \((\d+) optimal\))?"
                    r"(?:, (\d+) within it only)?", text, re.M)
    if ms:  # MILP_FARKAS_TOL set (T-0135): verdicts examined, those within the tolerance, nodes and strong-branching
        # children closed on them; with 2 the re-solves, those that became optimal and their pivots (one line per
        # search: the restarts' summed); with MILP_FARKAS_TOL_VERIFY (T-0554) the re-solves refused, and with
        # MILP_FARKAS_TOL_VERIFY_EXACT (T-0575) those closed on the ray's error-free margin instead; with
        # MILP_FARKAS_TOL_MODEL (T-0561) those widened by the model's tolerance and how many of them became optimal;
        # with MILP_FARKAS_TOL_MODEL=2 (T-0564) the verdicts within the model's tolerance only
        keys = ("farkas_tol_checked", "farkas_tol_within", "farkas_tol_nodes", "farkas_tol_children",
                "farkas_tol_resolves", "farkas_tol_optimal", "farkas_tol_pivots", "farkas_tol_refused",
                "farkas_tol_exact", "farkas_tol_model", "farkas_tol_model_optimal", "farkas_tol_model_within")
        for k, key in enumerate(keys):
            if k < 3 or any(m[k] for m in ms):
                rec[key] = sum(int(m[k] or 0) for m in ms)
    ms = re.findall(r"^Farkas rays at free columns \(MILP_FARKAS_FREE_TOL\): (\d+) rays refused that the old rules "
                    r"prove, (\d+) within the primal tolerance that the old rules prove beyond it; in (\d+) LPs, "
                    r"(\d+) of them infeasible all the same", text, re.M)
    if ms:  # MILP_FARKAS_FREE_TOL on (T-0555; verbosity 1 when a ray is counted, else 2, T-0701): rays refused that the
        # old rules prove, rays put within MILP_FARKAS_TOL's budget that the old rules prove beyond it, the LPs with
        # either, and of those the ones that ended infeasible all the same (one line per search: the restarts' summed)
        for k, key in enumerate(("free_tol_rays", "free_tol_within", "free_tol_solves", "free_tol_closed")):
            rec[key] = sum(int(m[k]) for m in ms)
    ms = re.findall(r"^Farkas free-column rules over the whole solve \(MILP_FARKAS_FREE_TOL; every LP of the solve, "
                    r"sub-MIPs included\): (\d+) LP spans took an implied side widened by the rows' tolerance, (\d+) ray "
                    r"columns certain by the rule alone", text, re.M)
    if ms:  # T-0592 / T-0701 (verbosity 1 when either is non-zero, else 2; a nested solve prints its own share first: the
        # last line is the whole). Both 0: the solve took the path it takes with the switch at 0.
        rec["free_tol_sides_total"], rec["free_tol_certain_total"] = (int(v) for v in ms[-1])
    ms = re.findall(r"^Farkas rays at infinite sides over the whole solve \(MILP_FARKAS_INF_FLOOR; every LP of the "
                    r"solve, sub-MIPs included\): (\d+) ray columns certain by their rounding bound alone", text, re.M)
    if ms:  # T-0894 (as T-0592's line: verbosity 1 when non-zero, else 2; the last line is the whole). 0: the solve took
        # the path it takes with the switch at 0.
        rec["inf_floor_certain"] = int(ms[-1])
    ms = re.findall(r"^Open-column rays \(MILP_LP_OPEN_RAY\): (\d+) optimal LPs with a candidate, (\d+) candidates, "
                    r"(\d+) tested, (\d+) rays accepted \((\d+) after a margin\), (\d+) refused; (\d+) node LPs below "
                    r"the root unbounded", text, re.M)
    if ms:  # MILP_LP_OPEN_RAY on (T-0588; verbosity 1, also when all are 0): optimal LPs with an open improving column
        # in the dual tolerance, such columns, those tested as rays, rays accepted (Unbounded) and those of them after
        # a margin round, refused; node LPs below the root answered Unbounded by it (one line per search: the
        # restarts' summed; sub-MIPs print none, their LPs are in their search's line)
        for k, key in enumerate(("open_ray_solves", "open_ray_candidates", "open_ray_tested", "open_ray_accepted",
                                 "open_ray_margin", "open_ray_refused", "open_ray_nodes")):
            rec[key] = sum(int(m[k]) for m in ms)
    ms = re.findall(r"^Row rays \(MILP_LP_OPEN_RAY=2; every LP of the solve, sub-MIPs included\): (\d+) optimal LPs with "
                    r"a candidate, (\d+) rows, (\d+) measured, (\d+) tested, (\d+) rays accepted \((\d+) after a margin\), "
                    r"(\d+) refused; (\d+) node LPs below the root unbounded; (\d+) nonzeros read, work (\d+)", text, re.M)
    if ms:  # MILP_LP_OPEN_RAY=2 (T-0844; verbosity 1 when an LP has a candidate row, else 2; a nested solve prints its own
        # share first: the last line is the whole). open_row_solves 0: the solve took the path it takes at =1.
        for k, key in enumerate(("open_row_solves", "open_row_rows", "open_row_ftrans", "open_row_tested",
                                 "open_row_accepted", "open_row_margin", "open_row_refused", "open_row_nodes",
                                 "open_row_scanned", "open_row_work")):
            rec[key] = int(ms[-1][k])
    ms = re.findall(r"^Conflict proofs keeping a tiny term on an unbounded column: (\d+), (\d+) of them accepted",
                    text, re.M)
    if ms:  # T-0185 (not with MILP_CONFLICT_FREEDROP=0): LP proofs that kept such a term, those accepted (per search)
        rec["conf_free_kept"] = sum(int(m[0]) for m in ms)
        rec["conf_free_kept_ok"] = sum(int(m[1]) for m in ms)
    ms = re.findall(r"^LP range repair \(MILP_LP_RANGE_REPAIR\): .*; (\d+) tiny entries blocked "
                    r"\(MILP_REPAIR_TINY_BLOCK\) in (\d+) repairs, (\d+) of them accepted", text, re.M)
    if ms:  # T-0380 (MILP_REPAIR_TINY_BLOCK on; the line at verbosity 1 when a repair fired): the optimal repairs'
        # clean-up pivots on an entry at or below the floor that the rule let block, the repairs with one, those of
        # them accepted (per search: the restarts' summed)
        for k, key in enumerate(("tiny_blocks", "tiny_repairs", "tiny_repaired")):
            rec[key] = sum(int(m[k]) for m in ms)
    ms = re.findall(r"^Farkas rays without charges \(MILP_FARKAS_STRICT\): (\d+) rays refused in (\d+) LPs, (\d+) pivots "
                    r"on entries below the ratio test's floor; the LPs: (\d+) infeasible on another ray, (\d+) optimal "
                    r"or at the cutoff, (\d+) unproven, \d+ at a limit; (\d+) nodes branched on without their LP "
                    r"\((\d+) roots\)", text, re.M)
    if ms:  # T-0428 (MILP_FARKAS_STRICT on; verbosity 1, when a ray was refused; restarts summed)
        for k, key in enumerate(("strict_rays", "strict_lps", "strict_pivots", "strict_proofs", "strict_points",
                                 "strict_unproven", "strict_nodes", "strict_roots")):
            rec[key] = sum(int(m[k]) for m in ms)
    ms = re.findall(r"^Farkas rays checked error-free \(MILP_FARKAS_RECHECK\): (\d+) refused rays, (\d+) proofs beyond "
                    r"the primal tolerance, (\d+) only within it(?:; (\d+) not learned from)?", text, re.M)
    if ms:  # T-0477 (MILP_FARKAS_RECHECK with MILP_FARKAS_STRICT; verbosity 1, when a ray was refused; restarts summed)
        # (recheck_unlearned, LPs no conflict was learned from: since T-0495)
        for k, key in enumerate(("recheck_rays", "recheck_proofs", "recheck_within", "recheck_unlearned")):
            rec[key] = sum(int(m[k] or 0) for m in ms)
    ms = re.findall(r"^LP implied row sides \(MILP_LP_LOGICAL_RANGE\): (\d+) safe bounds and Farkas checks with (\d+) "
                    r"row terms at an implied side", text, re.M)
    if ms:  # T-0357/T-0384 (the line at verbosity 2 when the rule took a row term): safe bounds and Farkas checks with
        # a row term at its implied side, such terms (per search: the restarts' summed)
        rec["logical_bounds"] = sum(int(m[0]) for m in ms)
        rec["logical_terms"] = sum(int(m[1]) for m in ms)
    ms = re.findall(r"^Fixed-integer LPs without the integers by the model's tolerance \(MILP_REDUCED_TOL\): rows of a "
                    r"tiny range (\d+) infeasible, (\d+) dropped, (\d+) widened; (\d+) infeasibility verdicts not proven",
                    text, re.M)
    if ms:  # T-0295 (verbosity 1, printed by a search whose tree ran and the rule acted; restarts summed)
        for k, key in enumerate(("rtol_infeasible", "rtol_dropped", "rtol_widened", "rtol_unproven")):
            rec[key] = sum(int(m[k]) for m in ms)
    ms = re.findall(r"^Fixed-integer LPs without a verdict re-solved with their singleton rows as bounds "
                    r"\(MILP_REDUCED_POINT\): (\d+), (\d+) points taken", text, re.M)
    if ms:  # T-0366 (verbosity 1, printed by a search whose tree ran and the rule acted; restarts summed)
        rec["rpoint_tried"] = sum(int(m[0]) for m in ms)
        rec["rpoint_taken"] = sum(int(m[1]) for m in ms)
    ms = re.findall(r"^Aggregation bounds loosened by their rounding \(MILP_AGG_ROUND; every presolve of the solve, "
                    r"sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0549 (verbosity 1, when non-zero; a nested solve prints its own share first: the last line is the whole)
        rec["agg_round"] = int(ms[-1])
    ms = re.findall(r"^Sparsify combinations not made, the new row only round-off \(MILP_SPARSIFY_PARALLEL; every "
                    r"presolve of the solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0552 (verbosity 1, when non-zero; a nested solve prints its own share first: the last line is the whole)
        rec["sparsify_parallel"] = int(ms[-1])
    ms = re.findall(r"^Aggregations decided by the error bound otherwise than by the limit \(MILP_AGG_PIVOT=2; (?:the "
                    r"top presolve and a restart's|every presolve of the solve, sub-MIPs included)\): (\d+)", text, re.M)
    if ms:  # T-0556 (verbosity 1, when non-zero; a nested solve prints its own share first: the last line is the whole;
        # the second wording is the line's before T-0621, whose sub-MIPs never reached the bound either)
        rec["agg_pivot_bound"] = int(ms[-1])
    ms = re.findall(r"^Probing bounds from a row's rounding only \(MILP_PROBE_CARRY_ROUND; every presolve of the "
                    r"solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0570 (as T-0552's line)
        rec["probe_carry_round"] = int(ms[-1])
    ms = re.findall(r"^Parallel column merges with bounds widened by their rounding \(MILP_PARCOL_ROUND; every "
                    r"presolve of the solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0602 (as T-0552's line)
        rec["parcol_round"] = int(ms[-1])
    ms = re.findall(r"^Substituted sides stored nearest the exact side \(MILP_SIDE_NEAREST; every presolve of the "
                    r"solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0603 (as T-0552's line)
        rec["side_nearest"] = int(ms[-1])
    ms = re.findall(r"^Rows changed by their fixed columns' exact sum \(MILP_FIXED_SIDE_EXACT; every presolve of the "
                    r"solve, sub-MIPs included\): (\d+) folded, (\d+) moved, (\d+) by more than 1e-9 of the side, "
                    r"(\d+) carries, (\d+) fixed early", text, re.M)
    if ms:  # T-0683; printed with MILP_FIXED_SIDE_EXACT set (not 0), zeros included: all 0 is the program without it;
        # at the default (2 since T-0830, the variable unset) only with a count, as T-0552's line
        rec["fixed_side"] = [int(v) for v in ms[-1]]
    ms = re.findall(r"^Rows changed for the least coefficient of their unfixed columns \(MILP_FIXED_SIDE_EXACT=2; every "
                    r"presolve of the solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0724; printed at value 2 set, zero included: 0 is value 1's program (unset: with a count only)
        rec["fixed_side_scaled"] = int(ms[-1])
    ms = re.findall(r"^Dual bounds changed by the activity's rounding \(MILP_DUALBD_ERR; every presolve of the solve, "
                    r"sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0607 (as T-0552's line)
        rec["dualbd_err"] = int(ms[-1])
    ms = re.findall(r"^Parallel rows merged otherwise for a dropped equation's rounding \(MILP_PARALLEL_EQ; every "
                    r"presolve of the solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0708 (as T-0552's line)
        rec["parallel_eq"] = int(ms[-1])
    ms = re.findall(r"^Parallel rows' given-back sides rounded outward \(MILP_PARALLEL_CARRY_OUT; every presolve of the "
                    r"solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0873 (as T-0552's line)
        rec["parallel_carry_out"] = int(ms[-1])
    ms = re.findall(r"^Singleton rows' bounds rounded outward \(MILP_SINGLETON_OUT; every presolve of the solve, "
                    r"sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0705 (as T-0552's line)
        rec["singleton_out"] = int(ms[-1])
    ms = re.findall(r"^Singleton rows on integer columns kept, the domain misses them \(MILP_SINGLETON_INT; every "
                    r"presolve of the solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0809 (as T-0552's line)
        rec["singleton_int"] = int(ms[-1])
    ms = re.findall(r"^Dominated columns decided otherwise by their rows' rounding \(MILP_DOM_CARRY; every presolve of "
                    r"the solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0703 (as T-0552's line)
        rec["dom_carry"] = int(ms[-1])
    ms = re.findall(r"^Dominated columns decided without their fixed columns' tolerance \(MILP_DOM_CARRY_ROUND; every "
                    r"presolve of the solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0858 (as T-0552's line)
        rec["dom_carry_round"] = int(ms[-1])
    ms = re.findall(r"^Forcing rows decided by the slack under their rounding \(MILP_FORCING_EXACT; every presolve of "
                    r"the solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0706 (as T-0552's line)
        rec["forcing_exact"] = int(ms[-1])
    ms = re.findall(r"^Rows infeasible by the absolute tolerance only \(MILP_ROW_INFEAS_ABS; every presolve of the "
                    r"solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0726 (as T-0552's line)
        rec["row_infeas_abs"] = int(ms[-1])
    ms = re.findall(r"^Cancelled coefficients and costs kept as data \(MILP_SUBST_EXACT; every presolve of the solve, "
                    r"sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0750 (as T-0552's line)
        rec["subst_exact"] = int(ms[-1])
    ms = re.findall(r"^Cancelled coefficients (?:dropped as round-off of earlier steps|taken at their exact values) "
                    r"\(MILP_SUBST_ROUNDOFF; [^)\n]*\): (\d+)", text, re.M)
    if ms:  # T-0861 (as T-0552's line); T-0867's wordings, which also count exact values, sides and exact postsolves
        rec["subst_roundoff"] = int(ms[-1])
    ms = re.findall(r"^Costs cancelled or kept by their steps' rounding, not the 1e-14 band \(MILP_COST_CANCEL_ROUND; "
                    r"every presolve of the solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0946 (as T-0552's line)
        rec["cost_cancel_round"] = int(ms[-1])
    ms = re.findall(r"^Free columns substituted beside a large integer coefficient and pairs of them merged "
                    r"\(MILP_FREE_COLS; every presolve of the solve, sub-MIPs included\): (\d+), (\d+)", text, re.M)
    if ms:  # T-1369 (as T-0552's line)
        rec["free_pivots"], rec["free_pairs"] = int(ms[-1][0]), int(ms[-1][1])
    ms = re.findall(r"^Coefficient tightenings kept from rounding below their gap \(MILP_COEF_TIGHT_ROUND; every presolve "
                    r"of the solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-1089 (as T-0552's line)
        rec["coef_tight_round"] = int(ms[-1])
    ms = re.findall(r"^Side records cut to the exact rows', sides moved back in and coefficients kept at their exact "
                    r"values \(MILP_EXACT_SIDE_RECORD; every presolve of the solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0926 (as T-0552's line)
        rec["exact_side_record"] = int(ms[-1])
    ms = re.findall(r"^Near copies of an equation replaced by their exact difference \(MILP_COPY_DIFF; every presolve "
                    r"of the solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0851's step, its line from T-0860 (as T-0552's line)
        rec["copy_diff"] = int(ms[-1])
    ms = re.findall(r"^Last-bit copies of an equation replaced by the one term they differ in \(MILP_COPY_DIFF_LAST; "
                    r"every presolve of the solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0860 (as T-0552's line)
        rec["copy_diff_last"] = int(ms[-1])
    ms = re.findall(r"^Variable bounds merged over cliques \(MILP_VI_AGG; every presolve of the solve, sub-MIPs included\): "
                    r"(\d+) rows for (\d+) more, (\d+) of binaries for (\d+) more", text, re.M)
    if ms:  # T-0967 (as T-0552's line): new rows and the rows that went, then the same for binary targets (level 2)
        rec["vi_agg_rows"], rec["vi_agg_gone"], rec["vi_agg_bin_rows"], rec["vi_agg_bin_gone"] = map(int, ms[-1])
    ms = re.findall(r"^Binary bounds merged over cliques before probing \(MILP_VI_BINARY_EARLY; the first presolve alone\): "
                    r"(\d+) rows for (\d+) more, (\d+) entries fewer", text, re.M)
    if ms:  # T-1046 (as T-0552's line): new rows, the rows that went beyond them, entries fewer
        rec["vi_early_rows"], rec["vi_early_gone"], rec["vi_early_entries"] = map(int, ms[-1])
    ms = re.findall(r"^Rows propagated with variable implications \(MILP_VI_PROP; every presolve of the solve, sub-MIPs "
                    r"included\): (\d+) binaries fixed, (\d+) integer bounds, (\d+) of these by the objective; (\d+) "
                    r"conflicts", text, re.M)
    if ms:  # T-0967 (as T-0552's line)
        rec["vi_prop_fixed"], rec["vi_prop_bounds"], rec["vi_prop_obj"], rec["vi_prop_conflicts"] = map(int, ms[-1])
    ms = re.findall(r"^ *Presolve variable bounds: (\d+) rows for (\d+) more, (\d+) of binaries for (\d+) more", text, re.M)
    if ms:  # T-0967: the first presolve that merged, the root's where it did
        rec["vi_agg_first"] = list(map(int, ms[0]))
    ms = re.findall(r"^ *Presolve variable implications: (\d+) binaries fixed, (\d+) integer bounds, (\d+) of these by the "
                    r"objective; (\d+) conflicts", text, re.M)
    if ms:
        rec["vi_prop_first"] = list(map(int, ms[0]))
    ms = re.findall(r"^Fixed columns' own rounding errors taken into their rows \(MILP_FIXED_VALUE_ERR; every presolve "
                    r"of the solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0756 (as T-0552's line)
        rec["fixed_value_err"] = int(ms[-1])
    ms = re.findall(r"^Rows' rounding errors less by their columns' present bounds \(MILP_COEF_ERR_RANGE; every "
                    r"presolve of the solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0772 (as T-0552's line)
        rec["coef_err_range"] = int(ms[-1])
    ms = re.findall(r"^Repair of the returned point \(MILP_ANSWER_REPAIR\): (\d+) tried, (\d+) taken", text, re.M)
    if ms:  # T-0825 (the caller's solve only; printed with the switch set, 0 0 at verbosity 2 without a miss)
        rec["answer_repair_tried"], rec["answer_repair"] = map(int, ms[-1])
    ms = re.findall(r"^Implied bounds not taken at the integer next to them \(MILP_IMPLIED_MARGIN; every presolve of "
                    r"the solve, sub-MIPs included\): (\d+)", text, re.M)
    if ms:  # T-0729 (as T-0552's line)
        rec["implied_margin"] = int(ms[-1])
    ms = re.findall(r"^Strong branching's closed children \(MILP_SB_PROOF; every search of the solve, sub-MIPs included\): "
                    r"(\d+) got the probe's cutoff as their bound \(main search \d+, sub-MIPs (\d+)\), (\d+) did not "
                    r"\(main search \d+, sub-MIPs (\d+)\)", text, re.M)
    if ms:  # T-1085 (verbosity 1 with MILP_SB_PROOF=2, one line per solve; given 0: the switch changed nothing)
        for key, v in zip(("given", "given_sub", "refused", "refused_sub"), ms[-1]):
            rec["sb_proof_" + key] = int(v)
    ms = re.findall(r"^Incumbents against a proven verdict \(main searches of the solve\): (\d+) searches, (\d+) with "
                    r"an incumbent beyond the proven bound, (\d+) beyond the tree's, (\d+) after an infeasible root LP "
                    r"\((\d+) within the tolerance only\); (\d+) of them OPTIMAL", text, re.M)
    if ms:  # T-0589 (verbosity 1, always printed by a solve that reached its end; a nested solve prints its own share
        # first: the last line is the whole)
        for k, key in enumerate(("contra_searches", "contra_root", "contra_tree", "contra_infeasible", "contra_within",
                                 "contra_optimal")):
            rec[key] = int(ms[-1][k])
    ms = re.findall(r"^Farkas within tolerance over the whole solve \(MILP_FARKAS_TOL_VERIFY, MILP_FARKAS_TOL_MODEL; "
                    r"every LP of the solve, sub-MIPs included\): (\d+) widened re-solves refused, (\d+) widened by "
                    r"the model's tolerance \((\d+) optimal\)(?:, (\d+) within it only)?", text, re.M)
    if ms:  # T-0562 / T-0566 (verbosity 1, when any is non-zero; a nested solve prints its own share first: the last
        # line is the whole). Absent: neither MILP_FARKAS_TOL_VERIFY nor MILP_FARKAS_TOL_MODEL acted in the solve.
        last = ms[-1]
        rec["farkas_tol_refused_total"], rec["farkas_tol_model_total"], rec["farkas_tol_model_optimal_total"] = (
            int(v) for v in last[:3])
        rec["farkas_tol_model_within_total"] = int(last[3] or 0)
    ms = re.findall(r"^Node LP caps \(MILP_NODE_LP_CAP, sub-MIPs included\): capped (\d+) \((\d+) at the relative "
                    r"cap, (\d+) at the work left\), requeued (\d+), branched without LP (\d+); repair LPs stopped at "
                    r"the work left (\d+)", text, re.M)
    if ms:  # T-0513 / T-0591 (each search's own counts, restarts summed; verbosity 1 when non-zero, else 2).
        # node_lp_cap_lines: the lines printed (absent: no search with a tree printed one at this verbosity).
        rec["node_lp_cap_lines"] = len(ms)
        (rec["node_lp_capped"], rec["node_lp_capped_rel"], rec["node_lp_capped_det"], rec["node_lp_requeued"],
         rec["node_lp_unsolved"], rec["node_lp_repair"]) = (sum(int(m[k]) for m in ms) for k in range(6))
    ms = re.findall(r"^LP solves stopped at a cap of MILP_FARKAS_RETRY_CAP \(every LP of the solve, sub-MIPs "
                    r"included\): (\d+) Farkas retries, (\d+) primal loops after dual phase 1", text, re.M)
    if ms:  # T-0559 / T-0591 (verbosity 1 when non-zero, else 2; a nested solve prints its own share first: the last
        # line is the whole)
        rec["farkas_retry_cap_lines"] = len(ms)
        rec["farkas_retry_capped"], rec["dinf_primal_capped"] = int(ms[-1][0]), int(ms[-1][1])
    ms = re.findall(r"^LP columns tiny in every row, scaled \(MILP_LP_COL_SCALE; every LP of the solve, sub-MIPs "
                    r"included\): (\d+) columns in (\d+) LPs, (\d+) solves(?:, (\d+) of the columns integer)?"
                    r"(?:; taken off by a refused ray (\d+) times, put back (\d+))?"
                    r"(?:; chosen again in (\d+) solves, changed in (\d+))?", text, re.M)
    if ms:  # T-0696, the switch on (verbosity 1 when non-zero, else 2; a nested solve prints its own share first: the
        # last line is the whole); the integer columns at MILP_LP_COL_SCALE=2 only (T-0766); the end only where a
        # refused ray took scales off, or where they were chosen again after that or a change of rows (T-0790)
        rec["col_scale_lines"] = len(ms)
        rec["col_scale_cols"], rec["col_scale_lps"], rec["col_scale_solves"] = (int(v) for v in ms[-1][:3])
        if ms[-1][3]:
            rec["col_scale_int_cols"] = int(ms[-1][3])
        if ms[-1][4]:
            rec["col_scale_off"], rec["col_scale_back"] = int(ms[-1][4]), int(ms[-1][5])
        if ms[-1][6]:
            rec["col_scale_again"], rec["col_scale_moved"] = int(ms[-1][6]), int(ms[-1][7])
    ms = re.findall(r"^Continuous columns brought to ordinary units \(MILP_COL_UNIT; every problem of the solve\): (\d+) "
                    r"columns in (\d+) problems, (\d+) solved again without", text, re.M)
    if ms:  # T-0762, on since T-0938 (verbosity 1 when non-zero, else 2; a nested solve prints its own share first:
        # the last line is the whole)
        rec["col_unit_lines"] = len(ms)
        rec["col_unit_cols"], rec["col_unit_problems"], rec["col_unit_again"] = (int(v) for v in ms[-1])
    ms = re.findall(r"^Continuous columns of quadratic models brought to ordinary units \(MILP_COL_UNIT_QUAD; every problem "
                    r"of the solve\): (\d+) columns in (\d+) problems, (\d+) solved again without", text, re.M)
    if ms:  # T-0770, the same for quadratic models
        rec["quad_unit_lines"] = len(ms)
        rec["quad_unit_cols"], rec["quad_unit_problems"], rec["quad_unit_again"] = (int(v) for v in ms[-1])
    ms = re.findall(r"^Quadratic presolve by the rows' own tolerance \(MILP_QP_PRESOLVE_ROWS; every problem of the solve\): "
                    r"(\d+) decisions changed in (\d+) problems, (\d+) left unreduced", text, re.M)
    if ms:  # T-0786, the switch on (verbosity 1 when non-zero, else 2; the last line is the whole)
        rec["qp_rows_lines"] = len(ms)
        rec["qp_rows_changed"], rec["qp_rows_problems"], rec["qp_rows_unreduced"] = (int(v) for v in ms[-1])
    m = re.search(r"^Exact check of the returned point \(MILP_ANSWER_EXACT_QUAD\): (\d+) linear rows, (\d+) quadratic rows, "
                  r"(\d+) column bounds, (\d+) integer columns missed, worst miss (\S+?)(?:; integer columns rounded .*?: "
                  r"(\d+) linear rows, (\d+) quadratic rows, (\d+) column bounds, (\d+) integer columns missed, worst miss "
                  r"(\S+?))?; status (\S+)(?: -> (\S+))?; ", text, re.M)
    if m:  # T-0787, the switch on (verbosity 1, zeros included; one line, of the top solve): the point and the rounded one
        rec["quad_exact_missed"] = sum(int(v) for v in m.group(1, 2, 3, 4))
        rec["quad_exact_worst"] = float(m[5])
        if m[6] is not None:
            rec["quad_exact_round_missed"] = sum(int(v) for v in m.group(6, 7, 8, 9))
            rec["quad_exact_round_worst"] = float(m[10])
        rec["quad_exact_refused"] = int(m[12] is not None)
        rec["quad_exact_again"] = int(re.search(r"^The returned point does not hold \(MILP_ANSWER_EXACT_QUAD\): .*; solved "
                                                r"again without presolve$", text, re.M) is not None)
    ms = re.findall(r"^Unbounded claims judged on the model's data \(MILP_LP_RAY_VERIFY; every LP of the solve, sub-MIPs "
                    r"included\): (\d+) claims, (\d+) proven, (\d+) refined, (?:\d+ held by a single column, )?(\d+) refused "
                    r"\((\d+) at the point\); (\d+) solved again unscaled \((\d+) optimal, (\d+) infeasible, (\d+) "
                    r"unbounded, (\d+) numeric\), (\d+) given up", text, re.M)
    if ms:  # T-0681, the switch on (verbosity 1 with a refused claim, else 2; a nested solve prints its own share first:
        # the last line is the whole)
        rec["ray_verify_lines"] = len(ms)
        for k, key in enumerate(("claims", "proven", "refined", "refused", "point", "retries", "optimal", "infeasible",
                                 "unbounded", "numeric", "final")):
            rec["ray_verify_" + key] = int(ms[-1][k])
    ms = re.findall(r"^Local MIP points refused by the rows' exact miss \(MILP_LMIP_EXACT; every local MIP of the "
                    r"solve\): (\d+) that the plain sum takes, in (\d+) runs$", text, re.M)
    if ms:  # T-0760, the switch on (verbosity 1 when non-zero, else 2 since T-0771; a nested solve prints its own share
        # first: the last line is the whole)
        rec["lmip_exact_lines"] = len(ms)
        rec["lmip_exact_refused"], rec["lmip_exact_runs"] = int(ms[-1][0]), int(ms[-1][1])
    m = re.search(r"^Answers refused by the final check \(MILP_ANSWER_RETRY\): (\d+), (\d+) repaired, (\d+) taken at a "
                  r"limit, (\d+) solved again, (\d+) taken from it; in those searches (\d+) points refused, (\d+) "
                  r"repaired, (\d+) nodes closed with every integer fixed; not solved again (\d+) with nothing proven "
                  r"about the integers, not taken (\d+) beyond what they may allow$", text, re.M)
    if m:  # T-0765, the switch on, zeros included (verbosity 1, once per solve)
        for k, key in enumerate(("refused", "repaired", "limit", "resolves", "taken", "points", "points_repaired",
                                 "leaves", "unproven", "refuted")):
            rec["answer_retry_" + key] = int(m.group(k + 1))
    ms = re.findall(r"^Cuts built again on the safe side of a rounded fraction \(MILP_CUT_FRAC_SAFE; every search of the "
                    r"solve, sub-MIPs included\), of them with a term lost, refused: Gomory (\d+) (\d+) (\d+), MIR (\d+) "
                    r"(\d+) (\d+), conflict (\d+) (\d+) (\d+)", text, re.M)
    if ms:  # T-0758 (verbosity 2, when not 0; the last line is the whole)
        for k, kind in enumerate(("gomory", "mir", "conflict")):
            for i, key in enumerate(("again", "lost", "refused")):
                rec[f"cut_frac_{kind}_{key}"] = int(ms[-1][3 * k + i])
    ms = re.findall(r"^Tableau rows that keep a tiny entry without a bound on its side \(MILP_TMIR_DROPVAL=2; every search "
                    r"of the solve, sub-MIPs included\): (\d+), (\d+) of them with a cut; on a column, not a logical: "
                    r"(\d+), (\d+) with a cut", text, re.M)
    if ms:  # T-0763 (verbosity 2, when not 0; the last line is the whole)
        rec["tmir_dropval_rows"], rec["tmir_dropval_cuts"] = int(ms[-1][0]), int(ms[-1][1])
        rec["tmir_dropval_col_rows"], rec["tmir_dropval_col_cuts"] = int(ms[-1][2]), int(ms[-1][3])
    ms = re.findall(r"^c-MIR cuts checked against their exact beta \(MILP_MIR_BETA_EXACT; every search of the solve, "
                    r"sub-MIPs included\): (\d+), side relaxed (\d+) \((\d+) of them made\), dropped (\d+)", text, re.M)
    if ms:  # T-0900 (verbosity 1 while the switch is on, zeros included; the last line is the whole)
        for k, key in enumerate(("cuts", "relaxed", "made", "dropped")):
            rec["mir_beta_" + key] = int(ms[-1][k])
    ms = re.findall(r"^Zero-half sums with a slack counted twice \(MILP_ZH_OVERLAP; rounds 2 to 4 of the first root cut "
                    r"loop\): loops (\d+), calls (\d+); discarded (\d+), with a common side (\d+), light (\d+), rebuilt "
                    r"(\d+); refused: inexact (\d+), range (\d+), parity (\d+); left (\d+), stopped (\d+), work (\d+); "
                    r"kept (\d+), fresh (\d+), selected (\d+), binding (\d+); at the end rows (\d+), binding (\d+)", text, re.M)
    if ms:  # T-1073 (as above)
        for k, key in enumerate(("loops", "calls", "discarded", "shared", "light", "rebuilt", "inexact", "range", "parity",
                                 "left", "stopped", "work", "kept", "fresh", "selected", "binding", "end_rows",
                                 "end_binding")):
            rec["zh_overlap_" + key] = int(ms[-1][k])
    ms = re.findall(r"^Row sums without their continuous columns \(MILP_CANCEL_AGG; every cut loop of the solve, sub-MIPs "
                    r"included\): (\d+) of (\d+) problems with one, (\d+) row sets, (\d+) source rows from (\d+) rows, "
                    r"(\d+) columns cancelled; (\d+) cuts, (\d+) in the last LPs; work (\d+) to detect, (\d+) to separate, "
                    r"stopped (\d+)", text, re.M)
    if ms:  # T-0978 (as above)
        for k, key in enumerate(("fired", "calls", "components", "sources", "rows", "cancelled", "cuts", "kept",
                                 "detect_work", "sepa_work", "stopped")):
            rec["cancel_agg_" + key] = int(ms[-1][k])
    ms = re.findall(r"^tmir cuts checked with their entries' rounding \(MILP_MIR_BETA_EXACT with MILP_TMIR_EXACT\): "
                    r"(\d+), relaxed for it (\d+) \((\d+) of them made\), not covered (\d+)", text, re.M)
    if ms:  # T-0900, its tableau part (as above)
        for k, key in enumerate(("tcuts", "tdecided", "tmade", "tuncovered")):
            rec["mir_beta_" + key] = int(ms[-1][k])
    ms = re.findall(r"^Order cycles \(MILP_ORDER_CYCLE; every search of the solve, sub-MIPs included\): cut loops with a "
                    r"cycle (\d+), arcs (\d+), nodes (\d+), components (\d+), packing rows (\d+); cuts found: cycle (\d+), "
                    r"subtour (\d+); rows left in the LPs (\d+), work ([^\s;]+)(?:; trials (\d+), kept (\d+), work of the "
                    r"others (\S+))?", text, re.M)
    if ms:  # T-0975 (verbosity 1 while the switch is on, zeros included; the last line is the whole)
        for k, key in enumerate(("loops", "arcs", "nodes", "components", "pack_rows", "cycle_cuts", "subtour_cuts", "left")):
            rec["order_cycle_" + key] = int(ms[-1][k])
        rec["order_cycle_work"] = float(ms[-1][8])
        if ms[-1][9]:  # loops that tried the cuts first, those that kept them, the work of the other trials
            rec["order_cycle_trials"], rec["order_cycle_kept"] = int(ms[-1][9]), int(ms[-1][10])
            rec["order_cycle_undone_work"] = float(ms[-1][11])
    m = re.search(r"^Unbounded rays: (\d+) checked, (\d+) rejected", text, re.M)
    if m:  # an LP's Unbounded claims and their ray checks (verbosity 2; 1 when one was rejected)
        rec["unbounded_checks"], rec["unbounded_failed"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"^MILP_MIR_CANCEL: (\d+) integer coefficients relaxed, (\d+) transformations given up", text, re.M)
    if m:  # T-0352 (printed at exit when the switch is set): c-MIR's integer coefficients relaxed as cancellation
        # residue over the process, and transformations given up (the relaxing bound infinite)
        rec["mir_cancel"], rec["mir_cancel_given_up"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"^Unscaled dual feasibility: (\d+) LP solves continued, (\d+) iterations", text, re.M)
    if m:  # LP solves that the scaled dual feasibility test would have stopped earlier, and their iterations
        rec["unscaled_solves"], rec["unscaled_iters"] = int(m.group(1)), int(m.group(2))
    # Verbosity 2 (T-0045): the primal clean-ups after the perturbation's removal at the root and in the whole run:
    # [clean-ups, their pivots, those that began with many dual infeasibilities, their pivots, those that reached
    # their cap, returns to the dual simplex (MILP_UNPERTURB_DUAL), dual iterations after them, returns declined].
    # Each search (a restart starts a new one) prints its root line, and its whole-search line only when its tree
    # ran: unperturb_root sums the root lines, unperturb each search's whole line (or its root line without one).
    root = whole = last = None
    add = lambda s, v: v if s is None else [a + b for a, b in zip(s, v)]
    for m in re.finditer(r"^(Unperturbation at the root|Unperturbation): (\d+) clean-ups \((\d+) pivots\), (\d+) "
                         r"began with many dual infeasibilities \((\d+) pivots\), (\d+) reached their cap; (\d+) returns"
                         r" to the dual simplex \((\d+) dual iterations after them\), (\d+) declined", text, re.M):
        v = [int(g) for g in m.groups()[1:]]
        if m.group(1) == "Unperturbation":
            whole, last = add(whole, v), None
        else:
            whole = whole if last is None else add(whole, last)
            root, last = add(root, v), v
    if last is not None:
        whole = add(whole, last)
    if root is not None:
        rec["unperturb_root"], rec["unperturb"] = root, whole
    # MILP_CUT_ROWTOL=64 (T-0258, counting only): closing decisions against the carried cut row tolerance, one line per
    # search (the restarts' summed; max_D and max_tol the largest, max_D_margin the margin printed with that max_D).
    # Per kind [decisions, with a carried row, D >= margin]; the closures of boxes with the debug solution as sol_*.
    carry = {}
    for ln in re.findall(r"^Cut row tolerance carried \(MILP_CUT_ROWTOL=64\): (.*)$", text, re.M):
        main, _, sol = ln.partition("debug_sol ")
        for pre, part in (("", main), ("sol_", sol)):
            for key, val in re.findall(r"(\w+)=([-+.\w/]+)", part):
                key = pre + key
                if "/" in val:
                    v = [int(x) for x in val.split("/")]
                    carry[key] = [a + b for a, b in zip(carry[key], v)] if key in carry else v
                elif key.startswith("max_"):
                    v = float(val)
                    if v >= carry.get(key, float("-inf")):
                        carry[key] = v
                        m = re.search(r"\(margin (\S+)\)", part) if key == "max_D" else None
                        if m:
                            carry["max_D_margin"] = float(m.group(1))
                else:
                    carry[key] = carry.get(key, 0) + int(val)
    if carry:
        rec["carry"] = carry
    # MILP_CUT_ROWTOL=128 (T-0262, the lazy form): node re-solves with the carried rows widened (and how many of them
    # closed the node, their LP iterations), the LP's own widenings (at a cutoff stop, at a ray), rows widened and the
    # iterations after them; one line per search, summed.
    lazy = {}
    for m in re.finditer(r"^Cut row tolerance carried, lazy \(MILP_CUT_ROWTOL=128\): node re-solves=(\d+) closed=(\d+)"
                         r" iterations=(\d+); LP widenings at cutoff stops=(\d+) rays=(\d+), rows widened=(\d+),"
                         r" iterations after them=(\d+)", text, re.M):
        for key, val in zip(("resolves", "resolve_closed", "resolve_its", "lp_stops", "lp_rays", "lp_rows", "lp_its"),
                            m.groups()):
            lazy[key] = lazy.get(key, 0) + int(val)
    if lazy:
        rec["carry_lazy"] = lazy
    # MILP_CARRY_WAIVE (T-0483): objective bounds whose carried tolerance D was waived (safe bounds, cutoff bounds) and
    # those where it was larger and charged; one line per search, summed (on and max_D: the largest).
    waive = {}
    for m in re.finditer(r"^Cut row tolerance waived \(MILP_CARRY_WAIVE\): on=(\d) safe bounds=(\d+) cutoff bounds=(\d+)"
                         r" charged=(\d+) max_D=(\S+)", text, re.M):
        for key, val in zip(("bounds", "cutoff_bounds", "charged"), m.groups()[1:4]):
            waive[key] = waive.get(key, 0) + int(val)
        waive["on"] = max(waive.get("on", 0), int(m.group(1)))
        waive["max_D"] = max(waive.get("max_D", 0.0), float(m.group(5)))
    if waive:
        rec["carry_waive"] = waive
    # MILP_ROOT_LNS_SKIP_GAP, MILP_ROOT_RENS_SKIP_GAP, MILP_ROOT_LNS_FIRST=2 (T-0950): where they changed the root
    # heuristics (every search of the solve); printed in the caller's solve when one is on, zeros included.
    m = re.search(r"^Root LNS near the bound \(MILP_ROOT_LNS_SKIP_GAP=\S+, MILP_ROOT_RENS_SKIP_GAP=\S+, "
                  r"MILP_ROOT_LNS_FIRST=\d+; every search of the solve\): LNS rounds (\d+) run inside the 0\.5% skip "
                  r"\((\d+) improved\), (\d+) skipped outside it; RENS (\d+) run inside it \((\d+) found\), (\d+) "
                  r"skipped outside it; (\d+) rounds before the dives \((\d+) improved, (\d+) closed the gap\)",
                  text, re.M)
    if m:
        rec["root_lns"] = dict(zip(("lns_inside", "lns_inside_won", "lns_outside", "rens_inside", "rens_found",
                                    "rens_outside", "first", "first_won", "first_closed"), map(int, m.groups())))
    # The whole-solve counts of a recogniser's switch (tools/regress_report.md, whose detector_lines reads the same
    # line), zeros included; first MILP_PACK_REPAIR (T-0731). The last line of a switch is the total.
    for m in re.finditer(r"^Detector (MILP_\w+)=(\S*) \(whole solve\): (.+)$", text, re.M):
        counts = {"value": m.group(2)}
        for word in m.group(3).split(","):
            key, _, val = word.strip().partition(" ")
            try:
                counts[key] = float(val) if key in ("scan_s", "action_s") else int(val)
            except ValueError:
                counts[key] = None
        rec.setdefault("detectors", {})[m.group(1)] = counts
    return rec


def log_tail(log_path, width=200):
    """The last non-empty line of a run's log (where a crashed run stopped), cut to `width`."""
    try:
        with open(log_path, "rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - 8192))
            lines = [ln.strip() for ln in fh.read().decode(errors="replace").splitlines() if ln.strip()]
    except OSError:
        return ""
    return lines[-1][:width] if lines else ""


def crash_report(log_path, rec):
    """popso's crash report in a crashed run's log (MILP_CRASH_TRACE=1, which main() sets; lib/crash_trace.py):
    puts its signal and stack lines and the resolved frames in the record ("crash_signal", "crash_stack",
    "crash_frames", or "crash_frames_error") and returns (the innermost resolved function or "", the log's last line
    before the report), or None without a report."""
    try:
        text = log_path.read_text(errors="replace")
    except OSError:
        return None
    rep = crash_trace.find_report(text)
    if rep is None:
        return None
    rec["crash_signal"] = rep["signal"]
    if rep["stack"]:
        rec["crash_stack"] = rep["stack"]
    try:
        frames = crash_trace.resolve(rep)
        rec["crash_frames"] = frames
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        frames = []
        rec["crash_frames_error"] = str(e)[:300]
    before = [ln.strip() for ln in rep["before"].splitlines() if ln.strip()]
    return (frames[0][:300] if frames else ""), (before[-1][:200] if before else "")


def counters_flag(solver_cmd):
    """The arguments that make popso print the counters which log_stats reads: since T-1344 its default log is a short
    one without them. A binary from before it prints them by default, and at verbosity 2 more lines, none fewer. Left
    out where the command sets a verbosity itself, and for a script (benchmarks/tools/highs_cli.py), which need not
    know the option: a script that runs popso passes it on its own."""
    if "--verbosity" in solver_cmd or any(w.endswith(".py") for w in solver_cmd):
        return []
    return ["--verbosity", "2"]


def run_one(path, args, solver_cmd, tmpdir, refs):
    name = inst_name(path)
    tmpdir.mkdir(parents=True, exist_ok=True)  # survive external cleanup of results/tmp
    sol_path = tmpdir / f"{name}.sol"
    if sol_path.exists():
        sol_path.unlink()
    cmd = solver_cmd + [str(path), "--sol", str(sol_path), "--time-limit", f"{args.time_limit:g}",
                        "--threads", str(args.threads), *counters_flag(solver_cmd)]
    if args.gap is not None:
        cmd += ["--gap", f"{args.gap:g}"]
    if args.mem_limit and not args.no_solver_mem_flag:
        cmd += ["--mem-limit", str(args.mem_limit)]
    if args.work_limit is not None:
        cmd += ["--work-limit", f"{args.work_limit:.15g}"]
    start_path = Path(args.starts) / f"{name}.sol" if args.starts else None
    if start_path is not None and start_path.exists():
        cmd += ["--start", str(start_path)]
    else:
        start_path = None
    prof_path = tmpdir / f"{name}.profile.json"
    if args.trace:
        if prof_path.exists():
            prof_path.unlink()
        cmd += ["--profile", str(prof_path)]
    log_path = tmpdir / f"{name}.log"
    grace = max(10.0, 0.2 * args.time_limit)
    if args.pair:
        # Paired comparison (ab.py): the other side's run of this instance should start at the same moment, so
        # both see the same load. Wait here, holding no slot, until the other side has reached this instance
        # too (both sides take the instances in the same order: no deadlock), or has ended.
        pdir, side = Path(args.pair), args.pair_side
        other = "B" if side == "A" else "A"
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / f"{name}.{side}").touch()
        t_end = time.time() + 3600
        while not (pdir / f"{name}.{other}").exists() and not (pdir / f"done.{other}").exists() and time.time() < t_end:
            time.sleep(0.2)
    # POPSO_SLOTS: wait for the run's threads and memory in the shared pool first (slots.py), outside the timing. Then
    # for the threads of a shared development machine (lib/localcap.py; nothing elsewhere).
    with slots.slot(args.threads, args.mem_limit or 0), localcap.hold(args.threads, shlex.join(cmd)), \
            open(log_path, "wb") as log:
        started = time.time()  # the run's start (epoch s): ab.py --queue shows from it that a pair ran side by side
        cpu0 = children_cpu()
        # RSS watchdog: kill at 125% of the limit given to the solver
        rc, reason, wall, peak = run_capped(cmd, args.time_limit + grace,
                                            args.mem_limit * 1.25 if args.mem_limit else None,
                                            stdout=log, stderr=subprocess.STDOUT)
        cpu1 = children_cpu()
    rec = {"instance": name, "file": repo_rel(path), "time": wall, "returncode": rc,
           "peak_rss_mb": round(peak, 1), "status": None, "objective": None, "class": None,
           "message": "", "started": round(started, 3)}
    if args.jobs == 1 and cpu1 is not None:  # processor seconds: cpu_time / time is the number of cores the run used
        rec["cpu_time"] = round(cpu1 - cpu0, 3)  # (with -j above 1 the other runs' would be in it)
    # The final dual bound from popso's summary line (None without one: killed, another solver, no bound),
    # kept for every status: at the time limit it is what the run proved (ab.py --bounds).
    dual = log_dual(log_path)
    rec["bound"] = dual[0] if dual and math.isfinite(dual[0]) else None
    rec.update(log_stats(log_path))  # search statistics from the solver log (popso's summary lines)
    if args.starts:
        rec["start"] = start_path is not None
    ref = refs.get(name)
    if ref:
        rec["ref_status"], rec["ref_objective"] = ref["status"], ref["objective"]
        ht = ref["times"].get("highs")
        if ht:
            rec["ref_highs_time"], rec["ref_highs_status"] = ht
        stt = ref["times"].get("scip")
        if stt:
            rec["ref_scip_time"], rec["ref_scip_status"] = stt
    if args.trace and prof_path.exists():
        # popso --profile: the incumbents over time, and the primal integral against the reference objective
        try:
            pts = primal.trace_points(json.loads(prof_path.read_text())["run"]["incumbents"])
            rec["incumbents"] = pts
            pi = primal.integral(pts, rec.get("ref_objective"), args.time_limit)
            if pi is not None:
                rec["primal_integral"] = pi
        except (OSError, ValueError, KeyError):
            pass
    if reason == "timeout":
        rec.update({"class": ERROR, "message": f"killed after {wall:.1f}s (time limit not respected)"})
        return rec
    if reason == "memlimit":
        rec.update({"class": MEMLIMIT, "status": MEMLIMIT,
                    "message": f"killed: RSS above {args.mem_limit * 1.25:.0f} MB (memory limit not respected)"})
        return rec
    crash = crash_of(rc)
    if crash:
        # A death is never "unsolved at the limit" (T-0117: SIGSEGVs went unseen for eight days that way).
        tail = log_tail(log_path)
        where = crash_report(log_path, rec)
        if where is not None:
            tail = rec["log_tail"] = where[1]
        rec.update({"class": CRASH, "crash": crash, "log_tail": tail,
                    "message": f"died: {crash}" + (f" in {where[0]}" if where and where[0] else "")
                               + ("; a stack overflow" if "stack overflow" in rec.get("crash_stack", "") else "")
                               + (f"; the log ends: {tail}" if tail else "; empty log")})
        return rec
    if not sol_path.exists():
        rec.update({"class": ERROR, "message": f"no .sol file written (exit code {rc})"})
        return rec
    sol = read_sol(sol_path)
    rec["status"], rec["objective"] = sol.status, sol.objective
    cls, msg, details = judge_sol(path, sol_path, sol, ref, args, tmpdir, dual)
    if cls == ERROR and msg.startswith("verifier: "):
        rec.update({"class": cls, "message": msg})
        return rec
    if sol.status == MEMLIMIT and cls == UNSOLVED:
        cls = MEMLIMIT
    if rc != 0 and cls != WRONG:
        cls, msg = ERROR, f"exit code {rc}; " + msg
        details.pop("verdict", None)
        details.pop("why", None)
        details.pop("numeric_point_off", None)
    if "numeric_point_off" in details:  # a hint, no answer: not to be read as the run's solution (gaps, reports)
        rec["objective"] = None
    rec.update({"class": cls, "message": msg, **{k: v for k, v in details.items() if k != "verify"}})
    if "verify" in details:
        v = details["verify"]
        # The point's violations three ways (lib/verdict.py): relative to the sides, absolute (the verdict's), and the
        # band's check ("band", from details); a quadratic row's absolute miss apart (it is judged by its terms' size).
        rec["max_viol"] = max(v["max_bound_viol"], v["max_row_viol"], v["max_int_viol"], v["max_logic_viol"])
        rec["abs_viol"], rec["feasible_rel"] = max(v["abs_viol"], v["max_int_viol"]), v["feasible_rel"]
        if v["quad_viol"] > 0:
            rec["quad_viol"] = v["quad_viol"]
    if args.keep_sols:
        rec["sol_file"] = str(sol_path)
    if (args.save_sols and sol.values and "verify" in details and cls not in (WRONG, ERROR)
            and "numeric_point_off" not in details):
        # A verified feasible point (optimal or not): a start file for later runs (--starts).
        Path(args.save_sols).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(sol_path, Path(args.save_sols) / f"{name}.sol")
        rec["saved_sol"] = True
    return rec


def size_of(name):
    parts = name.split("_")
    return parts[1] if len(parts) >= 3 else None


def resolve_solver(spec):
    """--solver value -> argv list. A plain existing path is taken as is (Windows paths contain
    backslashes, which shlex would eat); otherwise the string is split like a shell command. If
    the binary does not exist, also try <path>.exe and the multi-config layout
    <dir>/Release/<name>.exe (Visual Studio generators), so `--solver build/popso` works on Windows."""
    if os.path.exists(spec):
        cmd = [spec]
    elif os.name != "nt":
        cmd = shlex.split(spec)
    else:  # posix=False keeps the backslashes, but also the quotes around a word (T-0793)
        cmd = [w[1:-1] if len(w) > 1 and w[0] in "\"'" and w[-1] == w[0] else w for w in shlex.split(spec, posix=False)]
    exe = cmd[0]
    if not os.path.exists(exe):
        p = Path(exe)
        name = p.name if p.suffix == ".exe" else p.name + ".exe"
        for cand in (p.with_name(name), p.parent / "Release" / name):
            if cand.exists():
                cmd[0] = str(cand)
                break
    return cmd


MACHINE_KEYS = ("platform", "machine", "cpu_count", "cpu")  # what the meta says of the machine it ran on
RESUME_KEYS = ("time_limit", "threads", "mem_limit_mb", "gap", "work_limit", "opt_tol", "feas_tol", "int_tol")


def load_partial(path: Path):
    """Records of an earlier (possibly interrupted) run: a .jsonl written incrementally
    (first line {"meta": ...}, then one {"result": ...} per instance; a torn last line
    from a crash is ignored) or a finished .json.  Returns (meta, [records])."""
    if path.suffix == ".json":
        d = json.loads(path.read_text())
        return d["meta"], d["results"]
    meta, recs = None, []
    for ln in path.read_text().splitlines():
        try:
            d = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if "meta" in d:
            meta = d["meta"]
        elif "result" in d:
            recs.append(d["result"])
    if meta is None:
        raise ValueError(f"{path}: no meta line")
    return meta, recs


class _Terminated(Exception):
    pass


def _jobq():
    """tools/jobq.py (the job queue), or None in a checkout without it."""
    sys.path.insert(0, str(REPO / "tools"))
    try:
        import jobq
    except ImportError:
        return None
    finally:
        sys.path.pop(0)
    return jobq


DATA_DIRS = ("benchmarks/miplib/", "benchmarks/qplib/", "benchmarks/cblib/")  # linked in on every machine


def queue_plan(args, files):
    """--queue: the job's units (one per instance: the commit's run.py of that instance with the commit's build),
    or None after a message."""
    def no(msg):
        print(f"--queue: {msg}", file=sys.stderr)
        return None
    jobq = _jobq()
    if jobq is None:
        return no("the job queue (tools/jobq.py) is not in this checkout")
    for flag, val in (("--pair", args.pair), ("--starts", args.starts), ("--save-sols", args.save_sols),
                      ("--keep-sols", args.keep_sols), ("--no-save", args.no_save)):
        if val:
            return no(f"{flag} does not go with the queue")
    words = shlex.split(args.solver)
    exe = repo_rel(words[0]) if os.path.isabs(words[0]) else Path(words[0]).as_posix()
    if exe not in ("build/popso", "build-t/popso"):
        return no("the units run the commit's own build: --solver build/popso or build-t/popso (plus arguments)")
    try:
        sha12 = jobq.commit12(args.queue_commit, cwd=REPO)
    except jobq.QueueError as e:
        return no(str(e))
    tracked = set(subprocess.run(["git", "ls-tree", "-r", "--name-only", sha12, "--", "benchmarks"], cwd=REPO,
                                 capture_output=True, text=True).stdout.split())
    rels = []
    for f in files:
        r = repo_rel(f)
        if r not in tracked and not r.startswith(DATA_DIRS):
            return no(f"{_shown(f)} is not in {sha12[:7]}'s tree (nor a MIPLIB, QPLIB or CBLIB file)")
        rels.append(r)
    extra = []
    for flag, val, default in (("--reference", args.reference, BENCH / "reference" / "solutions.json"),
                               ("--miplib-solu", args.miplib_solu, BENCH / "reference" / "miplib_solu.json")):
        if Path(val).resolve() != default.resolve():
            r = repo_rel(val)
            if r not in tracked:
                return no(f"{flag} {val} is not in {sha12[:7]}'s tree")
            extra += [flag, r]
    dirty = subprocess.run(["git", "diff", "--quiet", sha12, "--", "src", "apps", "CMakeLists.txt",
                            "benchmarks/run.py", "benchmarks/lib"], cwd=REPO).returncode != 0
    if dirty:
        print(f"WARNING: --queue runs {sha12[:7]}'s committed tree; the local changes are not in it",
              file=sys.stderr)
    if args.queue_class == "count" and "--deterministic" not in words[1:]:
        print("WARNING: class count is for deterministic runs (their counts do not depend on the machine): "
              "--solver 'build/popso --deterministic', or --queue-class check", file=sys.stderr)
    mb = args.queue_mem or int(math.ceil(args.mem_limit * 1.25)) + 384
    vmem = min(args.verify_mem_limit, mb - 256) if args.verify_mem_limit else mb - 256
    cmd = ["python3", "benchmarks/run.py", "--solver", shlex.join([exe] + words[1:]),
           "-t", f"{args.time_limit:g}", "--threads", str(args.threads), "-j", "1",
           "--mem-limit", str(args.mem_limit), "--gap", repr(args.gap), "--opt-tol", repr(args.opt_tol),
           "--feas-tol", repr(args.feas_tol), "--int-tol", repr(args.int_tol),
           "--verify-mem-limit", str(vmem), "--verify-timeout", f"{args.verify_timeout:g}"] + extra
    cmd += ["--no-solver-mem-flag"] if args.no_solver_mem_flag else []
    cmd += ["--trace"] if args.trace else []
    # (before T-0131 the units ran without it, while the header recorded it)
    cmd += ["--work-limit", f"{args.work_limit:.15g}"] if args.work_limit is not None else []
    grace = max(10.0, 0.2 * args.time_limit)
    units = [{"cmd": shlex.join(cmd) + ' --out-dir "$POPSO_UNIT_OUT" --tag "$POPSO_NODE_JOB" ' + shlex.quote(r),
              "threads": args.threads, "mb": mb, "timeout": args.time_limit + grace + args.verify_timeout + 120,
              "sha": sha12, "needs": [(sha12, exe.split("/")[0])], "label": inst_name(f),
              # in a machine's slot pool (the server) a run reserves its --mem-limit, as a pool job's run does
              "hold": min(args.mem_limit, mb) if args.mem_limit else None}
             for f, r in zip(files, rels)]
    sha = subprocess.run(["git", "rev-parse", "--short", sha12], cwd=REPO, capture_output=True,
                         text=True).stdout.strip()
    return {"jobq": jobq, "sha12": sha12, "sha": sha, "units": units, "files": list(files)}


def queue_declare(args, queue):
    """The units' memory from the recorded peaks of their instances (untimed classes, without --queue-mem and
    --queue-full-mem; tools/jobq.py, declare_memory), in place, with a summary. Returns the units at their full
    memory by idx (jobq.collect's full), or None."""
    if args.queue_mem or args.queue_full_mem:
        return None
    jobq = queue["jobq"]
    full, rep = jobq.declare_memory(queue["units"], args.queue_class, [t for t in args.queue_tags.split(",") if t],
                                    args.queue_machine)
    for ln in jobq.declaration_lines(queue["units"], full, rep, [t for t in args.queue_tags.split(",") if t]):
        print(ln, flush=True)
    return full


def queue_job_name(args, queue, meta, stamp):
    """The queue job's name (known before the header is written, so the header carries it from the start)."""
    tag = re.sub(r"[^A-Za-z0-9._-]+", "-", args.tag)[:30]
    name = args.queue_name or f"run-{queue['sha']}-{stamp}" + (f"-{tag}" if tag else "")
    if args.queue_name and meta.get("resumed"):  # the interrupted run's job keeps its name
        name += f"-resume{len(meta['resumed'])}"
    return name


def job_progress_file(out_dir, name):
    """--queue-attach: the progress file (.jsonl) an earlier client of the queue job `name` left in out_dir (the
    newest, by its header's queue job), or None."""
    found = []
    for p in Path(out_dir).glob("*.jsonl"):
        try:
            with open(p) as fh:
                head = json.loads(fh.readline()).get("meta") or {}
        except (OSError, ValueError, AttributeError):
            continue
        if (head.get("queue") or {}).get("job") == name and not head.get("resumed"):
            found.append((p.stat().st_mtime, p))
    return max(found)[1] if found else None


def rewrite_header(jsonl, meta):
    """Replaces the .jsonl's first line (the header) with meta, keeping the records (atomic)."""
    if not jsonl.exists():
        return
    lines = jsonl.read_text().splitlines(keepends=True)
    tmp = jsonl.with_suffix(".jsonl.tmp")
    tmp.write_text(json.dumps({"meta": meta}) + "\n" + "".join(lines[1:]))
    tmp.replace(jsonl)


def run_queued(args, files, queue, meta, stamp, record):
    """Submits the units (queue_plan; unit idx = index in files) and records each instance's result as its unit
    comes back."""
    assert len(queue["units"]) == len(files) and all(u["label"] == inst_name(f) for u, f in zip(queue["units"], files))
    if not files:  # --resume with every instance recorded
        return
    jobq = queue["jobq"]
    name = queue["meta"]["job"]  # (queue_job_name: in the header from the start)
    what = f"run.py {len(files)} instance(s), -t {args.time_limit:g}, {args.solver}"
    again = {"cls": args.queue_class, "prio": args.queue_prio, "tags": [t for t in args.queue_tags.split(",") if t],
             "info": {"what": what}, "machine": args.queue_machine}
    full = queue_declare(args, queue)  # (after --resume dropped the recorded instances: idx = index in files)
    attached = queue.get("attached", False)  # (main: --queue-attach found the job in the queue)
    if not attached:
        try:
            jobq.submit(queue["units"], name, **again)
        except jobq.QueueError as e:
            print(f"--queue: {e}", file=sys.stderr)
            raise SystemExit(2)
    print(f"queue job {name}{' (attached: it was queued already)' if attached else ''} ({len(files)} units; "
          f"tools/jobq.py status / cancel {name})", flush=True)
    machines = set()

    def on_unit(u):
        f = files[u["idx"]]
        rec = None
        js = sorted(Path(u["out"]).glob("*.json")) if u["exit"] is not None else []
        if js:
            d = json.loads(js[-1].read_text())
            if d.get("results"):
                rec = d["results"][0]
                if not machines:  # the platform of the first unit's machine: the run's own, or (a resume) its
                    # "resumed" entry's; the first run's fields stay
                    (meta["resumed"][-1] if args.resume else meta).update(
                        {k: d["meta"].get(k) for k in MACHINE_KEYS})
        if rec is None:
            last = ""
            if u["log"].exists():
                lines = [ln for ln in u["log"].read_text(errors="replace").splitlines() if ln.strip()]
                last = lines[-1][:200] if lines else ""
            why = "cancelled" if u["exit"] is None else f"exit {u['exit']}"
            rec = {"instance": inst_name(f), "file": repo_rel(f), "time": 0.0, "returncode": u["exit"],
                   "peak_rss_mb": 0.0, "status": None, "objective": None, "class": ERROR,
                   "message": f"queue unit failed ({why}" + (f"; {u['note']}" if u.get("note") else "")
                              + f"): {last} (log: tools/jobq.py log "
                              + (f"{u['retry']} 0" if u.get("retry") else f"{name} {u['idx']}") + ")"}
        rec["machine"] = u["machine"]
        if u["machine"]:
            machines.add(u["machine"])
            queue["meta"]["machines"] = sorted(machines)
        record(rec)

    def progress(n):
        print(f"queue: {n['done']} of {len(files)} done, {n['running']} running, "
              f"{n['waiting'] + n['sent']} waiting", file=sys.stderr, flush=True)
    try:  # a unit stopped over a lowered declaration runs again in full (job <name>-m<idx>): its result counts
        final = jobq.collect(name, on_unit, progress=progress, full=full, again=again)
    except BaseException:
        jobq.cancel(name)
        print(f"queue job {name} cancelled", file=sys.stderr)
        raise
    if final != "done":
        print(f"queue job {name} {final}", file=sys.stderr)


def select_files(args):
    """The instance files the arguments select (None, after a message, if there are none)."""
    set_files = [f for s in args.set for f in read_set(s)]
    missing = [str(f) for f in set_files if not f.exists()]
    if missing:
        print(f"{len(missing)} instance file(s) of the set are missing (run benchmarks/miplib/download.py "
              f"--wide / --benchmark?): {missing[:5]}", file=sys.stderr)
        return None
    pats = args.instances or ([] if set_files else [str(BENCH / ("miplib" if args.miplib else "instances"))])
    files = expand(pats + [str(f) for f in set_files])
    if args.miplib and not args.instances and not set_files and Path(args.miplib_solu).exists():
        d = json.loads(Path(args.miplib_solu).read_text())
        subset = set(d.get("sets", {}).get("subset", d["instances"]))
        files = [f for f in files if inst_name(f) in subset]
    if args.sizes:
        allowed = set(args.sizes.split(","))
        files = [f for f in files if size_of(inst_name(f)) in allowed or inst_name(f).startswith("lpsanity")]
    if args.max_size:
        lim = SIZE_ORDER.index(args.max_size)
        files = [f for f in files if size_of(inst_name(f)) not in SIZE_ORDER
                 or SIZE_ORDER.index(size_of(inst_name(f))) <= lim]
    if args.families:
        fams = tuple(args.families.split(","))
        files = [f for f in files if inst_name(f).split("_")[0] in fams]
    if args.exclude:
        rx = re.compile(args.exclude)
        files = [f for f in files if not rx.search(inst_name(f))]
    if not files:
        print("no instances selected", file=sys.stderr)
        return None
    return files


def read_expected(path, solver_cmd):
    """The instances that --expect-solved's file has as solved in the solver's mode."""
    mode = "deterministic" if "--deterministic" in solver_cmd else "default"
    rows = [ln.split("#")[0].split() for ln in Path(path).read_text().splitlines()]
    return {r[0] for r in rows if mode in r[1:]}


def named_first(files, path):
    """files with those that --order's file names first, in its order; the others keep theirs."""
    place = {}
    for name in Path(path).read_text().split():
        place.setdefault(name, len(place))
    return sorted(files, key=lambda f: place.get(inst_name(f), len(place)))


def _on_sigterm(signum, frame):
    raise _Terminated()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--verify-worker"]:
        return verify_worker(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instances", nargs="*", help="files, globs or directories "
                    "(default: benchmarks/instances; with --miplib: benchmarks/miplib)")
    ap.add_argument("--solver",
                    help="solver binary (or quoted command); required except with --list. It gets --verbosity 2, whose "
                         "log has the counters of the records, unless the command sets one or is a .py script")
    ap.add_argument("-t", "--time-limit", type=float, default=60.0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("-j", "--jobs", type=int, default=1,
                    help="instances run concurrently (default 1: clean timings and low memory; "
                         "shared machine: keep <= 2)")
    ap.add_argument("--mem-limit", type=int, default=2048,
                    help="memory limit per solver run in MB, passed as --mem-limit to the solver "
                         "and enforced by an RSS watchdog at 125%% (0 = none)")
    ap.add_argument("--work-limit", type=float, metavar="W",
                    help="popso --work-limit W (deterministic mode: stop once the summary's work count reaches W, "
                         "status ITERATION_LIMIT, counted as unsolved; the time limit stays)")
    ap.add_argument("--gap", type=float, default=1e-6,
                    help="relative MIP gap passed to the solver as --gap (default 1e-6; "
                         "the correctness check uses --opt-tol independently)")
    ap.add_argument("--no-solver-mem-flag", action="store_true",
                    help="do not pass --mem-limit to the solver (watchdog only)")
    ap.add_argument("--miplib", action="store_true", help="run the downloaded MIPLIB subset (48)")
    ap.add_argument("--set", action="append", default=[],
                    help="instance list: a name in benchmarks/sets/ (e.g. miplib_wide) or a file; "
                         "one path per line, relative to the repo root; repeatable")
    ap.add_argument("--sizes", help="comma list, e.g. tiny,small (generated instances only)")
    ap.add_argument("--max-size", help="include sizes up to this one, e.g. medium")
    ap.add_argument("--families", help="comma list of family prefixes")
    ap.add_argument("--exclude", help="regex of instance names to skip")
    ap.add_argument("--reference", default=str(BENCH / "reference" / "solutions.json"))
    ap.add_argument("--miplib-solu", default=str(BENCH / "reference" / "miplib_solu.json"))
    ap.add_argument("--opt-tol", type=float, default=1e-6, help="relative objective tolerance")
    ap.add_argument("--feas-tol", type=float, default=1e-6)
    ap.add_argument("--int-tol", type=float, default=1e-6)
    ap.add_argument("--out-dir", default=str(BENCH / "results"))
    ap.add_argument("--tag", default="", help="label appended to the result file name")
    ap.add_argument("--pair", metavar="DIR", help="rendezvous directory of a paired comparison (set by ab.py)")
    ap.add_argument("--pair-side", choices=["A", "B"], default="A")
    ap.add_argument("--no-save", action="store_true", help="do not write result files")
    ap.add_argument("--keep-sols", action="store_true", help="keep .sol/.log under results/tmp")
    ap.add_argument("--starts", metavar="DIR",
                    help="warm starts: an instance with a file DIR/<instance>.sol gets it as --start <file> "
                         "(the others run without a start; the record's \"start\" says which)")
    ap.add_argument("--save-sols", metavar="DIR",
                    help="copy every verified feasible solution to DIR/<instance>.sol (start files for --starts, "
                         "e.g. from a short run of this solver or of benchmarks/tools/highs_cli.py)")
    ap.add_argument("--trace", action="store_true",
                    help="popso only: pass --profile and record each run's incumbents over time and its primal "
                         "integral over the time limit (mean primal gap to the reference objective, lib/primal.py)")
    ap.add_argument("--strict", action="store_true",
                    help="exit code 1 also when an instance is not solved (errors, limits; for CI)")
    ap.add_argument("--resume", metavar="FILE",
                    help="continue an interrupted run: FILE is its results/<stamp>_<sha>.jsonl (or a "
                         "finished .json); instances recorded there are skipped, new results are "
                         "appended to it and the final .json/.csv get its name. Use the same command "
                         "line (the solver with its options, time limit, threads, gap, memory limit must match)")
    ap.add_argument("--redo", default="",
                    help="with --resume: comma list of classes to run again (e.g. error,memlimit)")
    ap.add_argument("--verify-mem-limit", type=int, default=4096,
                    help="memory cap (MB) of the Python verifier process (reads the MPS file; large "
                         "MIPLIB instances need GBs; 0 = none)")
    ap.add_argument("--verify-timeout", type=float, default=900.0,
                    help="wall-clock limit (s) of the Python verifier process")
    g = ap.add_argument_group("the development gate", "what tools/gate.sh adds to stop early (T-0803); which "
                              "instances run, and how each one runs, stays the same")
    g.add_argument("--stop-on-failure", action="store_true",
                   help="end the run at the first instance that is an error, WRONG, a CRASH or memlimit, or that "
                        "--expect-solved names and is unsolved: the summary line then begins \"instances <n> of <m> "
                        "(stopped at the first failure)\", a last line names the instance, and the exit code is 1")
    g.add_argument("--expect-solved", metavar="FILE",
                   help="with --stop-on-failure: the instances that must be solved, a line \"<instance> <modes>\" for "
                        "each (modes: default, deterministic or both, after the solver's --deterministic)")
    g.add_argument("--order", metavar="FILE", help="run the instances that FILE names (one per line) first, in its "
                                                   "order; the summary keeps the usual one")
    g.add_argument("--first", type=int, metavar="N",
                   help="run only the first N instances: the summary line begins \"instances N of <m>\", and the rest "
                        "runs with --resume and the results file")
    ap.add_argument("--list", action="store_true", help="print the selected instance files and exit")
    q = ap.add_argument_group("job queue", "--queue runs every instance as one unit of the job queue "
                              "(tools/jobq.py, a development tool that not every checkout has): on the queue's "
                              "machines, each with the commit's own tree, run.py and build; the results come back "
                              "here and are recorded as usual (with the machine of each run)")
    q.add_argument("--queue", action="store_true", help="run the instances through the job queue (--solver "
                   "build/popso or build-t/popso, plus arguments: the commit's build on the machine)")
    q.add_argument("--queue-commit", default="HEAD", help="the commit whose tree and build run (default HEAD)")
    q.add_argument("--queue-prio", default="normal", choices=["now", "normal", "background"])
    q.add_argument("--queue-class", default="count", choices=["count", "check", "timed", "timed-abs"],
                   help="count (deterministic counts, any machine), check, timed (times: the timed-capable machines "
                        "only) or timed-abs (absolute times: every run alone on --queue-machine)")
    q.add_argument("--queue-machine", help="--queue-class timed-abs: the machine (its name in the queue's machines "
                                           "file)")
    q.add_argument("--queue-tags", default="", help="comma list of machine tags the units need")
    q.add_argument("--queue-name", help="the job's name (default run-<sha>-<time>[-<tag>])")
    q.add_argument("--queue-attach", action="store_true",
                   help="with --queue-name: if that job is in the queue already (the same units), collect it instead "
                        "of submitting it (a client started again after it died: tools/jobq.py client). Every "
                        "finished unit's result is taken again, the memory reruns go on, and the results go to the "
                        "file the first client started (its .jsonl in --out-dir, rewritten), else to a new one")
    q.add_argument("--queue-mem", type=int,
                   help="memory of a unit in MB, also its cap (default 1.25 x --mem-limit + 384: the solver's "
                        "watchdog limit and the harness; the verifier gets the same cap at most). Without it a "
                        "unit of an untimed class (count, check) declares the memory its instance took in the "
                        "queue's recorded runs on the machines' platform (1.5x, at least 1 GB) when that is below "
                        "the default; a unit the runner stops over the lower figure runs again with the default, "
                        "as the job <name>-m<idx>, and only that run counts (tools/jobq.py peaks)")
    q.add_argument("--queue-full-mem", action="store_true",
                   help="every unit declares the default (or --queue-mem), whatever the recorded peaks say")
    q.add_argument("--queue-dry-run", action="store_true",
                   help="print the units the job would have (memory declared, full and held) and the first one's "
                        "command, and stop: nothing is submitted or written")
    ap.add_argument("--judge", metavar="SOL", help="no solving: the verdict on this .sol of the one instance named "
                    "(exit code 1: WRONG or unreadable)")
    ap.add_argument("--bound", type=float, metavar="V", help="--judge: the bound reported with it (the log's "
                    "\"Bound:\" line), judged as a run's is")
    args = ap.parse_args(argv)

    if not args.solver and not args.list and not args.judge:
        ap.error("the following arguments are required: --solver")
    if args.judge:
        if len(args.instances) != 1 or not Path(args.instances[0]).is_file() or not Path(args.judge).is_file():
            ap.error("--judge needs one instance file and a .sol file")
        path, sol = Path(args.instances[0]), read_sol(Path(args.judge))
        with tempfile.TemporaryDirectory() as td:
            cls, msg, details = judge_sol(path, Path(args.judge), sol,
                                          load_references(args.reference, args.miplib_solu).get(inst_name(path)),
                                          args, Path(td), None if args.bound is None else (args.bound, False))
        print(f"{inst_name(path)}: class {cls}, verdict {details.get('verdict', '-')}, why {details.get('why', '-')}"
              + (f": {msg}" if msg else ""))
        return 1 if cls in (WRONG, ERROR) else 0
    solver_cmd = resolve_solver(args.solver) if args.solver else []
    # popso's crash report (T-0630): a run that dies of a signal writes its stack into its log, and crash_report
    # resolves it. It changes nothing the solver computes. MILP_CRASH_TRACE=0 in the caller's environment keeps it off.
    os.environ.setdefault("MILP_CRASH_TRACE", "1")
    if not args.list and not args.queue and not os.path.exists(solver_cmd[0]) and len(solver_cmd) == 1:
        print(f"solver binary not found: {solver_cmd[0]}", file=sys.stderr)
        return 2
    files = select_files(args)
    if files is None:
        return 2
    if args.list:
        for f in files:
            print(_shown(f))
        return 0
    queue = None
    if args.queue:
        queue = queue_plan(args, files)
        if queue is None:
            return 2
        if args.queue_dry_run:
            full = queue_declare(args, queue)
            us = queue["units"]
            print(f"--queue-dry-run: the job would have these {len(us)} units ({args.queue_class}, "
                  f"{args.queue_prio}, tags {args.queue_tags or '-'}):")
            for i, u in enumerate(us):
                was = int(full[i]["mb"]) if full else int(u["mb"])
                print(f"  #{i:<4} {u['label']:<36} threads {u['threads']:>2}  mb {u['mb']:>6}"
                      + (f" (full {was})" if was != u["mb"] else " (full)") + f"  hold {u.get('hold')}")
            if us:
                print("the first unit's command:\n" + us[0]["cmd"])
            return 0
        if args.queue_attach and not args.queue_name:
            ap.error("--queue-attach needs --queue-name")
        if args.queue_attach and args.resume:
            ap.error("--queue-attach does not go with --resume (the resumed file has grown since: other units)")
    elif args.queue_dry_run or args.queue_full_mem or args.queue_attach:
        ap.error("--queue-dry-run, --queue-full-mem and --queue-attach go with --queue")
    if not args.queue:
        localcap.refuse("run.py", args.jobs, args.threads, argv,
                        "python3 benchmarks/run.py --queue --queue-name <task>-<what> --queue-tags node {}")
    if (args.stop_on_failure or args.order or args.first is not None) and (args.queue or args.pair):
        ap.error("--stop-on-failure, --order and --first do not go with --queue or --pair")
    if args.first is not None and args.first < 1:
        ap.error("--first needs a number above 0")
    if args.expect_solved and not args.stop_on_failure:
        ap.error("--expect-solved goes with --stop-on-failure")
    selected = files
    try:
        expected = read_expected(args.expect_solved, solver_cmd) if args.expect_solved else set()
        if args.order:
            files = named_first(files, args.order)
    except OSError as e:
        print(f"--expect-solved / --order: {e}", file=sys.stderr)
        return 2

    refs = load_references(args.reference, args.miplib_solu)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    sha = queue["sha"] if queue else git_sha()
    out_dir = Path(args.out_dir)
    # The result files and the scratch folder. The process id: two runs started in the same second keep apart (T-0990).
    base = f"{stamp}-{os.getpid()}_{sha}" + (f"_{args.tag}" if args.tag else "")
    meta = {
        "timestamp": stamp, "git_sha": sha, "solver": _strip_repo(args.solver), "time_limit": args.time_limit,
        "threads": args.threads, "jobs": args.jobs, "mem_limit_mb": args.mem_limit,
        "gap": args.gap, "work_limit": args.work_limit, "judge": JUDGE,
        "opt_tol": args.opt_tol,
        "feas_tol": args.feas_tol, "int_tol": args.int_tol, "argv": [_strip_repo(a) for a in argv],
        "platform": platform.platform(), "machine": platform.machine(),
        "cpu_count": os.cpu_count(), "cpu": cpu_model(),
    }
    if queue:
        queue["meta"] = meta["queue"] = {"commit": queue["sha12"]}  # run_queued adds the job and the machines
    done, skipped = [], []  # records of the run being resumed; their files
    if args.resume:
        if args.no_save:
            print("--resume and --no-save exclude each other", file=sys.stderr)
            return 2
        rpath = Path(args.resume)
        try:
            old_meta, done = load_partial(rpath)
        except (OSError, ValueError, KeyError) as e:
            print(f"cannot resume from {rpath}: {e}", file=sys.stderr)
            return 2
        diff = {k: (old_meta.get(k), meta[k]) for k in RESUME_KEYS if old_meta.get(k) != meta[k]}
        # The solver's command with its options, the mode (--deterministic) among them; spaces do not count (T-0826).
        if (old_meta.get("solver") or "").split() != meta["solver"].split():
            diff["solver"] = (old_meta.get("solver"), meta["solver"])
        if diff:
            print(f"cannot resume {rpath}: settings differ (old, new): {diff}", file=sys.stderr)
            return 2
        if old_meta.get("judge") != JUDGE:
            print("WARNING: the results to resume were judged by other rules (lib/verdict.py)", file=sys.stderr)
        if old_meta.get("git_sha") != sha:
            print(f"WARNING: resuming a run of {old_meta.get('git_sha')} with {sha}", file=sys.stderr)
        redo = {c.strip() for c in args.redo.split(",") if c.strip()}
        done = [r for r in done if r["class"] not in redo]
        # The first run's platform fields stay; this run's go to its own entry (with --queue: the first unit's
        # machine's, set as it comes back).
        resumed = list(old_meta.get("resumed", [])) + [
            {"timestamp": stamp, "git_sha": sha, "argv": meta["argv"], "kept": len(done),
             **({} if queue else {k: meta[k] for k in MACHINE_KEYS})}]
        meta = {**old_meta, "resumed": resumed}
        out_dir = rpath.parent
        base = rpath.name.removesuffix(".jsonl").removesuffix(".json")
        finished = {r["instance"] for r in done}
        skipped = [f for f in files if inst_name(f) in finished]
        files = [f for f in files if inst_name(f) not in finished]
        if queue:  # the units of the instances still to run, in the order of files (a unit's idx indexes files)
            queue["units"] = [u for u, f in zip(queue["units"], queue["files"]) if inst_name(f) not in finished]
            queue["files"] = files
            # this run's queue commit, job and machines go to its "resumed" entry; meta["queue"] stays the first
            # run's (if that one ran through the queue)
            resumed[-1]["queue"] = queue["meta"]
        print(f"resuming {rpath}: {len(done)} instance(s) recorded, {len(skipped)} of the selection "
              f"skipped, {len(files)} to run")
    if queue and files:  # the job's name goes into the header now; its machines as units come back, and at the end
        queue["meta"]["job"] = queue_job_name(args, queue, meta, stamp)
    if queue and files and args.queue_attach:
        name = queue["meta"]["job"]
        try:
            queue["attached"] = queue["jobq"].same_job(name, queue["units"])
        except queue["jobq"].QueueError as e:
            print(f"--queue-attach: {e}", file=sys.stderr)
            return 2
        prev = job_progress_file(out_dir, name) if queue["attached"] and not args.no_save else None
        if prev:  # the first client's file and header; its records are dropped: collect gives every unit again
            try:
                old_meta, _ = load_partial(prev)
            except (OSError, ValueError) as e:
                print(f"--queue-attach: cannot read {_shown(prev)} ({e}); the results go to a new file",
                      file=sys.stderr)
            else:
                meta = old_meta
                base = prev.name.removesuffix(".jsonl")
                print(f"--queue-attach: the results go to the first client's {_shown(prev)} (rewritten)")
        if queue["attached"]:
            queue["meta"] = meta.setdefault("queue", queue["meta"])
            queue["meta"]["attached"] = queue["meta"].get("attached", []) + [stamp]
    n_all = len(skipped) + len(files)
    if args.first is not None:
        files = files[:args.first]
    jsonl = out_dir / f"{base}.jsonl"
    if not args.no_save:
        out_dir.mkdir(parents=True, exist_ok=True)
        # (re)write the header and the kept records; also drops --redo records and a torn last line
        tmp = jsonl.with_suffix(".jsonl.tmp")
        with open(tmp, "w") as fh:
            fh.write(json.dumps({"meta": meta}) + "\n")
            for r in done:
                fh.write(json.dumps({"result": r}) + "\n")
        tmp.replace(jsonl)
    tmpdir = BENCH / "results" / "tmp" / base  # with the tag: concurrent runs (ab.py) keep apart
    tmpdir.mkdir(parents=True, exist_ok=True)

    print(f"running {len(files)} instances, time limit {args.time_limit:g}s, threads {args.threads}, "
          f"gap {args.gap:g}, mem {args.mem_limit} MB, "
          + (f"through the job queue ({args.queue_class}, {args.queue_prio})" if queue else f"jobs {args.jobs}")
          + f", solver {args.solver} @ {sha}")
    if not args.no_save:
        print(f"progress: {_shown(jsonl)}  (after an interruption: same command + --resume {_shown(jsonl)})")
    hdr = f"{'instance':<40} {'class':<8} {'status':<11} {'objective':>18} {'ref':>18} {'time':>8} {'highs':>8}"
    print(hdr)
    print("-" * len(hdr))
    recs = list(done)

    def show(r):
        def f(x):
            return f"{x:.10g}" if isinstance(x, (int, float)) and x is not None else "-"
        ht = r.get("ref_highs_time")
        line = (f"{r['instance']:<40} {r['class']:<8} {str(r['status']):<11} {f(r['objective']):>18} "
                f"{f(r.get('ref_objective')) if r.get('ref_status') == OPTIMAL else str(r.get('ref_status', '-')):>18} "
                f"{r['time']:>8.2f} {(f'{ht:.2f}' if ht is not None else '-'):>8}")
        if r["class"] in (WRONG, CRASH):
            line += f"   <<<<<< {r['class']}: {r['message']}"
        elif r["class"] == ERROR or r.get("verdict") == IN_BAND or r.get("gap_open") or r.get("numeric_point_off"):
            line += f"   << {r['message']}"
        print(line, flush=True)

    def record(r):
        show(r)
        recs.append(r)
        if not args.no_save:
            # one line per finished instance: a crash loses at most the instances still running
            with open(jsonl, "a") as fh:
                fh.write(json.dumps({"result": r}) + "\n")
                fh.flush()
                os.fsync(fh.fileno())

    def ends_run(r):  # --stop-on-failure
        return args.stop_on_failure and (r["class"] in (ERROR, WRONG, CRASH, MEMLIMIT)
                                         or (r["class"] == UNSOLVED and r["instance"] in expected))

    stopped = None  # the record that ended the run
    old_term = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        if queue:
            run_queued(args, files, queue, meta, stamp, record)
        elif args.jobs > 1:
            with ThreadPoolExecutor(max_workers=args.jobs) as ex:
                futs = [ex.submit(run_one, p, args, solver_cmd, tmpdir, refs) for p in files]
                try:
                    for fut in as_completed(futs):
                        record(fut.result())
                        if ends_run(recs[-1]):
                            stopped = recs[-1]
                            for fu in futs:
                                fu.cancel()
                            kill_all()
                            break
                except BaseException:
                    for fu in futs:
                        fu.cancel()
                    kill_all()
                    raise
        else:
            for p in files:
                record(run_one(p, args, solver_cmd, tmpdir, refs))
                if ends_run(recs[-1]):
                    stopped = recs[-1]
                    break
    except (KeyboardInterrupt, _Terminated):
        kill_all()
        print(f"\ninterrupted; {len(recs)} instance(s) recorded", file=sys.stderr)
        if not args.no_save:
            print(f"continue with the same command plus  --resume {_shown(jsonl)}", file=sys.stderr)
        return 130
    finally:
        if queue and files and not args.no_save:  # the header completed: the machines (and platform) of the units
            rewrite_header(jsonl, meta)
        if args.pair:  # release the other side's waiting runs
            Path(args.pair).mkdir(parents=True, exist_ok=True)
            (Path(args.pair) / f"done.{args.pair_side}").touch()
        signal.signal(signal.SIGTERM, old_term)
    order = {inst_name(f): i for i, f in enumerate(selected if args.order else skipped + files)}
    recs.sort(key=lambda r: order.get(r["instance"], -1))

    # ----------------------------------------------------------- summary
    tl = args.time_limit
    n = len(recs)
    by = {}
    for r in recs:
        by[r["class"]] = by.get(r["class"], 0) + 1
    solved = by.get(OK, 0) + by.get(NOREF, 0)
    wrong = [r for r in recs if r["class"] == WRONG]
    crashed = [r for r in recs if r["class"] == CRASH]
    inband = [r for r in recs if r.get("verdict") == IN_BAND]
    gapopen = [r for r in recs if r.get("gap_open")]  # right by the reference, the run's own bound leaves the gap open
    pointoff = [r for r in recs if r.get("numeric_point_off")]  # ended NUMERIC with a point that misses the model

    def eff_time(r):
        return min(r["time"], tl) if r["class"] in (OK, NOREF) else tl

    ours = [eff_time(r) for r in recs]

    def ref_eff(r, key):
        t, st = r.get(f"ref_{key}_time"), r.get(f"ref_{key}_status")
        if t is None:
            return None
        return min(t, tl) if st in (OPTIMAL, INFEASIBLE, UNBOUNDED, INF_OR_UNBD) else tl

    summary = {
        "instances": n,
        "solved": solved,
        "wrong": len(wrong),
        "in_band": len(inband),
        "gap_open": len(gapopen),
        "numeric_point_off": len(pointoff),
        "unsolved": by.get(UNSOLVED, 0),
        "memlimit": by.get(MEMLIMIT, 0),
        "errors": by.get(ERROR, 0) + len(crashed),  # crashes included (the gate's "errors 0")
        "crash": len(crashed),
        "classes": by,
        "sgm_time": sgm(ours),
        "sgm_shift": 1.0,
        "time_limit": tl,
    }
    for key in REF_SOLVERS:
        pairs = [(eff_time(r), ref_eff(r, key)) for r in recs]
        pairs = [p for p in pairs if p[1] is not None]
        if pairs:
            summary[f"ref_{key}_instances"] = len(pairs)
            summary[f"ref_{key}_solved"] = sum(1 for p in pairs if p[1] < tl)
            summary[f"ref_{key}_sgm_time"] = sgm([p[1] for p in pairs])
            summary[f"ours_sgm_time_on_{key}_set"] = sgm([p[0] for p in pairs])

    print("-" * len(hdr))
    fallbacks = [r["instance"] for r in recs if r.get("presolve_fallback")]
    summary["presolve_fallbacks"] = len(fallbacks)
    part = (f" of {n_all} (stopped at the first failure)" if stopped
            else f" of {n_all}" if args.first is not None and n < n_all else "")
    print(f"instances {n}{part}  solved {solved}  unsolved {by.get(UNSOLVED, 0)}  memlimit {by.get(MEMLIMIT, 0)}  "
          f"errors {by.get(ERROR, 0) + len(crashed)}  "
          f"WRONG {len(wrong)}, in band {len(inband)}  CRASH {len(crashed)}  gap open {len(gapopen)}  "
          f"numeric point off {len(pointoff)}"
          + (f"  PRESOLVE FALLBACKS {len(fallbacks)}" if fallbacks else ""))
    for r in inband:  # the message begins with "in band: "
        print(f"{r['instance']} {r['message']}")
    if fallbacks:
        print(f"!!! presolve fallback (postsolved point violated the model, solved again without presolve): "
              f"{', '.join(fallbacks[:20])}")
    polish = [r for r in recs if r.get("polish_resolve")]
    if polish:  # MILP_POLISH_RESOLVE=1 (T-0358)
        kept = [r["instance"] for r in polish if r.get("polish_resolve_kept")]
        summary["polish_resolves"], summary["polish_resolves_kept"] = len(polish), len(kept)
        print(f"polish refusal re-solves (MILP_POLISH_RESOLVE): {len(polish)} instances "
              f"({', '.join(r['instance'] for r in polish[:20])}), {len(kept)} not finished (presolved answer kept)"
              + (f": {', '.join(kept[:20])}" if kept else ""))
    pis = [r["primal_integral"] for r in recs if r.get("primal_integral") is not None]
    if pis:
        summary["primal_integral_mean"] = sum(pis) / len(pis)
        print(f"primal integral / time limit (mean over the {len(pis)} instances with a reference objective): "
              f"{summary['primal_integral_mean']:.4f}")
    print(f"shifted geometric mean time (shift 1s, unsolved = {tl:g}s): popso {summary['sgm_time']:.3f}s", end="")
    for key in REF_SOLVERS:
        if f"ref_{key}_sgm_time" in summary:
            print(f" | {key} {summary[f'ref_{key}_sgm_time']:.3f}s "
                  f"(solved {summary[f'ref_{key}_solved']}/{summary[f'ref_{key}_instances']})", end="")
    print()
    for key in REF_SOLVERS:
        if f"ref_{key}_sgm_time" in summary and summary[f"ref_{key}_instances"] != n:
            print(f"  (on the {summary[f'ref_{key}_instances']} instances with {key} times: "
                  f"popso {summary[f'ours_sgm_time_on_{key}_set']:.3f}s)")
    print("  note: reference times are from reference/solutions.json (measured separately, "
          "possibly on another machine / with a longer time limit)")

    if not args.no_save:
        tmp = out_dir / f"{base}.json.tmp"
        tmp.write_text(json.dumps({"meta": meta, "summary": summary, "results": recs}, indent=1) + "\n")
        tmp.replace(out_dir / f"{base}.json")
        jsonl.unlink(missing_ok=True)  # everything is in the .json now
        cols = ["instance", "class", "status", "objective", "ref_status", "ref_objective", "time", "peak_rss_mb",
                "ref_highs_time", "ref_scip_time", "gap_to_ref", "max_viol", "returncode", "verdict", "why", "message"]
        with open(out_dir / f"{base}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in recs:
                w.writerow(r)
        print(f"results: {out_dir / (base + '.json')}")
    if not args.keep_sols:
        failing = {r["instance"] for r in recs if r["class"] in (WRONG, ERROR, CRASH)}
        for f in tmpdir.glob("*"):
            if f.stem not in failing:
                f.unlink()
        try:
            tmpdir.rmdir()
        except OSError:
            print(f"logs of failing runs kept in {tmpdir}")

    if wrong or crashed:
        print("\n" + "!" * 78)
        if wrong:
            print(f"!!! {len(wrong)} WRONG ANSWER(S):")
            for r in wrong:
                print(f"!!!   {r['instance']}: {r['message']}")
        if crashed:
            print(f"!!! {len(crashed)} CRASH(ES) (the solver died; logs kept in {_shown(tmpdir)}):")
            for r in crashed:
                print(f"!!!   {r['instance']}: {r['message']}")
        print("!" * 78)
    if stopped:
        why = stopped["message"] or f"status {stopped['status']}"
        print(f"stopped at the first failure: {stopped['instance']}: {stopped['class']}"
              + (" but expected solved" if stopped["class"] == UNSOLVED else "") + f": {why}")
    if wrong or crashed or stopped:
        return 1
    if args.strict and solved < n:
        print(f"--strict: {n - solved} of {n} instances not solved")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
