#!/usr/bin/env python3
"""Compute reference results for the benchmark instances.

Solves every instance with HiGHS and SCIP, cross-checks that they agree
(and with the hand-derived answers of the lpsanity cases and the MIPLIB
.solu values), verifies every returned solution with our independent
Python MPS reader (lib/mps.py), and writes benchmarks/reference/solutions.json.

    .venv/bin/python benchmarks/reference.py                      # everything
    .venv/bin/python benchmarks/reference.py --jobs 6 --time-limit 600
    .venv/bin/python benchmarks/reference.py 'benchmarks/instances/tsp_*' --update
    .venv/bin/python benchmarks/reference.py --recompute          # no solving
    .venv/bin/python benchmarks/reference.py --set miplib_benchmark --resume \
        --time-limit 120 --threads 4 --jobs 1                     # resumable overnight run
    .venv/bin/python benchmarks/reference.py --set miplib_benchmark --rel-gap 1e-6 \
        --out benchmarks/reference/x_gap1e-6.json                  # at popso's relative gap
    .venv/bin/python benchmarks/reference.py --merge part1.json part2.json ... --out all.json

The solvers stop at a relative gap of --rel-gap and an absolute gap of --abs-gap (default 1e-9 each,
or POPSO_REF_GAP for both); the result file's meta records them, with each solver's options
(settings) and version. --merge combines the files of partial runs (e.g. one per instance and
solver, run as separate jobs with the same options) into --out and judges every instance again.

Each (instance, solver) pair runs in its own subprocess with a hard timeout,
single-threaded by default.  With --jobs > 1 several solves run in parallel,
so reported times are slightly noisier than on an idle machine.  Each solver
process is memory-capped (--mem-limit MB, default 2048): RLIMIT_AS/DATA in
the worker where enforced, SCIP limits/memory, and an RSS watchdog in the
parent that kills the process (status "memlimit").
The machine is shared: keep --jobs <= 3.

The output file is rewritten (atomically) after every finished instance, so an
interrupted run keeps all finished instances; --resume continues it.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))

import slots  # noqa: E402
from lib import localcap, mps  # noqa: E402
from lib.solu import load_solu_json  # noqa: E402
from lib.solfile import INF_OR_UNBD, INFEASIBLE, OPTIMAL, TIMELIMIT, UNBOUNDED  # noqa: E402
from lib.verdict import band_check, in_band  # noqa: E402

DEFAULT_OUT = BENCH / "reference" / "solutions.json"
OBJ_RTOL = 1e-6


def rel_diff(a, b):
    return abs(a - b) / max(1.0, abs(a), abs(b))


# ---------------------------------------------------------------- worker

def worker(solver, path, time_limit, threads, mem_mb, rel_gap, abs_gap):
    from lib import refsolvers
    from lib.proc import limit_self

    limit_self(mem_mb)
    try:
        res = refsolvers.SOLVERS[solver](path, time_limit, threads, want_solution=True,
                                         mem_mb=mem_mb, rel_gap=rel_gap, abs_gap=abs_gap)
    except MemoryError:
        print(json.dumps({"status": "memlimit", "objective": None, "bound": None, "time": None}))
        return
    sol = res.pop("solution", None)
    model = mps.read_mps(path)
    res["_model"] = {"stats": model.stats(), "sense": model.sense}  # popped by the parent
    if sol is not None:
        v = mps.verify(model, sol)
        res["verify"] = {
            # by the relative measure, the reference solvers' own (lib/verdict.py); the absolute miss beside it
            "feasible": v.feasible_rel,
            "abs_viol": max(v.abs_viol, v.max_int_viol),
            "objective": v.objective,
            "max_viol": max(v.max_bound_viol, v.max_int_viol, v.max_row_viol, v.max_logic_viol),
            "worst": v.worst,
        }
        if v.feasible_rel:  # should it be better than the reference: in band or WRONG (run.py's load_references)
            res["verify"]["band"] = band_check(model, sol)
    print(json.dumps(res))


def stats_worker(path):
    m = mps.read_mps(path)
    print(json.dumps({"stats": m.stats(), "sense": m.sense}))


def model_info(path, mem_mb):
    """(stats dict, sense) of a model, read in a memory-capped subprocess; ({}, 1) if
    that fails (e.g. a huge model above the cap)."""
    import tempfile

    from lib.proc import run_capped

    cmd = [sys.executable, str(Path(__file__).resolve()), "--stats-worker", str(path)]
    with tempfile.TemporaryFile("w+") as out:
        rc, reason, _, _ = run_capped(cmd, 1800, mem_mb * 1.1 if mem_mb else None, stdout=out,
                                      stderr=subprocess.DEVNULL)
        out.seek(0)
        lines = [ln for ln in out.read().splitlines() if ln.startswith("{")]
    if reason or rc != 0 or not lines:
        print(f"  warning: could not read {path} for its statistics ({reason or f'exit {rc}'})",
              file=sys.stderr)
        return {}, 1
    d = json.loads(lines[-1])
    return d["stats"], d["sense"]


def worker_cmd(solver, path, time_limit, threads, mem_mb, rel_gap, abs_gap):
    """The command of one solve's subprocess (main's --worker); repr keeps the gaps' exact values."""
    return [sys.executable, str(Path(__file__).resolve()), "--worker", solver, str(path),
            "--time-limit", str(time_limit), "--threads", str(threads), "--mem-limit", str(mem_mb),
            "--rel-gap", repr(float(rel_gap)), "--abs-gap", repr(float(abs_gap))]


def run_task(solver, path, time_limit, threads, mem_mb, rel_gap, abs_gap):
    import tempfile

    from lib.proc import run_capped

    cmd = worker_cmd(solver, path, time_limit, threads, mem_mb, rel_gap, abs_gap)
    # POPSO_SLOTS: each solve holds its threads and memory in the shared pool (slots.py), as run.py's do; and its threads
    # on a shared development machine (lib/localcap.py; nothing elsewhere).
    with slots.slot(threads, mem_mb or 0), localcap.hold(threads, f"{solver} {path}"), \
            tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        # grace: the worker also reads the model in Python (minutes for the largest MIPLIB files)
        rc, reason, wall, peak = run_capped(cmd, time_limit * 1.5 + 300, mem_mb * 1.1 if mem_mb else None,
                                            stdout=out, stderr=err)
        out.seek(0)
        err.seek(0)
        stdout, stderr = out.read(), err.read()
    if reason == "timeout":
        return {"status": TIMELIMIT, "objective": None, "bound": None, "time": wall,
                "error": "hard timeout (killed)"}
    if reason == "memlimit":
        return {"status": "memlimit", "objective": None, "bound": None, "time": wall,
                "error": f"killed: RSS above {mem_mb} MB"}
    lines = [ln for ln in stdout.splitlines() if ln.startswith("{")]
    if rc != 0 or not lines:
        if "MemoryError" in stderr or "bad_alloc" in stderr:
            return {"status": "memlimit", "objective": None, "bound": None, "time": wall,
                    "error": "out of memory"}
        return {"status": "error", "objective": None, "bound": None, "time": wall,
                "error": (stderr or stdout)[-2000:]}
    r = json.loads(lines[-1])
    if r.get("time") is None:  # the worker's MemoryError report has no solver time
        r["time"] = wall
    r["peak_rss_mb"] = round(peak, 1)
    return r


# ------------------------------------------------------------- consensus

def consensus(name, results, sense=1, expected=None):
    """Combine per-solver results. Returns (consensus dict, agree, notes)."""
    notes = []
    agree = True
    ok = {s: r for s, r in results.items()
          if r and "skipped" not in r and r["status"] not in ("error", "memlimit")}
    for s, r in results.items():
        if r and r.get("status") == "error":
            notes.append(f"{s}: error: {r.get('error', '')[:200]}")
    # verification of returned solutions
    for s, r in ok.items():
        v = r.get("verify")
        if v is None:
            continue
        if not v["feasible"]:
            agree = False
            notes.append(f"{s}: returned solution FAILS verification: {v['worst']}")
        if r["objective"] is not None and rel_diff(v["objective"], r["objective"]) > OBJ_RTOL:
            agree = False
            notes.append(f"{s}: reported objective {r['objective']} != recomputed {v['objective']}")
    # a solver whose solution fails verification does not get a vote
    ok = {s: r for s, r in ok.items() if (r.get("verify") or {}).get("feasible", True)}
    statuses = {s: r["status"] for s, r in ok.items()}
    opt = {s: r["objective"] for s, r in ok.items() if r["status"] == OPTIMAL}
    final = {"status": "unknown", "objective": None, "bound": None}
    if opt:
        vals = list(opt.values())
        if any(v is None for v in vals) or max(vals) - min(vals) > OBJ_RTOL * max(1.0, *map(abs, vals)):
            agree = False
            notes.append(f"optimal objectives disagree: {opt}")
        final["status"] = OPTIMAL
        # prefer highs > scip for the reported value
        for s in ("highs", "scip"):
            if s in opt and opt[s] is not None:
                final["objective"] = final["bound"] = opt[s]
                break
        for s, st in statuses.items():
            if st in (INFEASIBLE, UNBOUNDED, INF_OR_UNBD):
                agree = False
                notes.append(f"{s} says {st} but others found optimum")
    else:
        sts = set(statuses.values())
        decided = sts & {INFEASIBLE, UNBOUNDED}
        if len(decided) > 1:
            agree = False
            notes.append(f"status disagreement: {statuses}")
        if decided:
            final["status"] = decided.pop() if len(decided) == 1 else "unknown"
        elif INF_OR_UNBD in sts:
            final["status"] = INF_OR_UNBD
        elif sts == {TIMELIMIT} or TIMELIMIT in sts:
            final["status"] = TIMELIMIT
            prim = [r["objective"] for r in ok.values() if r["objective"] is not None]
            bnds = [r["bound"] for r in ok.values() if r["bound"] is not None]
            if prim:
                final["objective"] = min(prim) if sense > 0 else max(prim)
            if bnds:
                final["bound"] = max(bnds) if sense > 0 else min(bnds)
    # timelimit results must be consistent with the optimum
    if final["status"] == OPTIMAL and final["objective"] is not None:
        z = final["objective"]
        for s, r in ok.items():
            if r["status"] != TIMELIMIT:
                continue
            if r["objective"] is not None and sense * (z - r["objective"]) > OBJ_RTOL * max(1, abs(z)):
                agree = False
                notes.append(f"{s} found incumbent {r['objective']} better than optimum {z}")
            if r["bound"] is not None and sense * (r["bound"] - z) > OBJ_RTOL * max(1, abs(z)):
                agree = False
                notes.append(f"{s} bound {r['bound']} beyond optimum {z}")
    if expected is not None:
        est, eobj = expected
        if final["status"] != est or (eobj is not None and (
                final["objective"] is None or rel_diff(final["objective"], eobj) > OBJ_RTOL)):
            agree = False
            notes.append(f"hand-derived expectation {expected} not met (got {final['status']}, "
                         f"{final['objective']})")
    return final, agree, notes


# ------------------------------------------------------------------ main

def judge(n, res, sense, expected, hand_only, solu):
    """Consensus for one instance from its per-solver results `res`, plus the
    hand-derived expectations (lpsanity) and the MIPLIB .solu cross-check."""
    if n in hand_only:
        est, eobj = expected[n]
        final = {"status": est, "objective": eobj, "bound": eobj}
        agree = True
        notes = ["MPS semantics differ between readers (negative UP bound); reference is "
                 "the hand-derived answer, solver results informational"]
    else:
        final, agree, notes = consensus(n, res, sense, expected.get(n))
    if n in solu and solu[n]["status"] in (OPTIMAL, INFEASIBLE):
        # MIPLIB instance: cross-check against the official .solu value
        z, zs = solu[n].get("objective"), solu[n]["status"]
        for s_, r in res.items():
            if "skipped" in r or r.get("status") not in (OPTIMAL, INFEASIBLE, TIMELIMIT):
                continue
            if r["status"] in (OPTIMAL, INFEASIBLE) and r["status"] != zs:
                agree = False
                notes.append(f"{s_}: status {r['status']} but MIPLIB solu says {zs}")
            elif zs == OPTIMAL and r.get("objective") is not None and in_band(
                    sense, r["objective"], z, OBJ_RTOL, (r.get("verify") or {}).get("band")):
                notes.append(f"{s_}: {r['objective']} in band: better than MIPLIB solu {z}, its point feasible within "
                             "1e-6")
            elif zs == OPTIMAL and r["status"] == OPTIMAL and rel_diff(r["objective"], z) > OBJ_RTOL:
                agree = False
                notes.append(f"{s_}: optimum {r['objective']} != MIPLIB solu {z}")
            elif zs == OPTIMAL and r.get("objective") is not None and \
                    sense * (z - r["objective"]) > OBJ_RTOL * max(1, abs(z)):
                agree = False
                notes.append(f"{s_}: incumbent {r['objective']} better than MIPLIB optimum {z}")
        if final["status"] not in (OPTIMAL, INFEASIBLE):
            notes.append(f"no solver proved the result; MIPLIB solu: {zs} {z}")
    return final, agree, notes


def load_solu():
    """miplib_solu.json's instances with benchmarks/miplib/solu_corrections.txt applied."""
    return load_solu_json(BENCH / "reference" / "miplib_solu.json")


def recompute(out_path, names):
    """Re-derive status/objective/bound/agree/notes of the stored entries from
    their stored per-solver results (no solving)."""
    from generators import lp_sanity
    data = json.loads(out_path.read_text())
    expected = lp_sanity.expected_by_instance()
    hand_only = lp_sanity.hand_derived_only_instances()
    solu = load_solu()
    changed = 0
    for n, e in data["instances"].items():
        if names and n not in names:
            continue
        sense = -1 if e.get("sense") == "max" else 1
        final, agree, notes = judge(n, e["solvers"], sense, expected, hand_only, solu)
        new = {**final, "agree": agree, "notes": notes}
        old = {k: e.get(k) for k in new}
        if old != new:
            changed += 1
            print(f"  {n}: {old['status']} {old['objective']} -> {new['status']} {new['objective']}"
                  + ("" if agree else "  (DISAGREE)"))
        e.update(new)
    out_path.write_text(json.dumps(data, indent=1, sort_keys=False) + "\n")
    print(f"recomputed {out_path}: {changed} entr{'y' if changed == 1 else 'ies'} changed")
    return 0



def expand(patterns):
    files = []
    for p in patterns:
        pp = Path(p)
        if pp.is_dir():
            files += sorted(pp.glob("*.mps")) + sorted(pp.glob("*.mps.gz"))
        else:
            files += [Path(f) for f in sorted(glob.glob(p))]
    seen, out = set(), []
    for f in files:
        if f.resolve() not in seen:
            seen.add(f.resolve())
            out.append(f)
    return out


def repo_rel(path) -> str:
    """Path relative to the repository root; absolute only where no relative one exists (Windows, another drive)."""
    p = Path(os.path.abspath(path))
    for cand in (p, p.resolve()):
        if cand.is_relative_to(BENCH.parent):
            return cand.relative_to(BENCH.parent).as_posix()
    try:
        return os.path.relpath(p, BENCH.parent)
    except ValueError:
        return str(p)


def inst_name(path: Path):
    n = path.name
    for ext in (".mps.gz", ".mps"):
        if n.endswith(ext):
            return n[: -len(ext)]
    return path.stem


def versions():
    v = {"python": platform.python_version(), "platform": platform.platform(),
         "machine": platform.machine()}
    try:
        import highspy
        h = highspy.Highs()
        v["highs"] = h.version() if hasattr(h, "version") else "?"
    except Exception:  # noqa: BLE001
        pass
    try:
        import pyscipopt
        v["scip"] = str(pyscipopt.Model().version())
        v["pyscipopt"] = pyscipopt.__version__
    except Exception:  # noqa: BLE001
        pass
    return v


def gap_value(s):
    """argparse type of --rel-gap / --abs-gap: a finite number >= 0."""
    try:
        v = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {s!r}") from None
    if not math.isfinite(v) or v < 0:
        raise argparse.ArgumentTypeError(f"a gap is a finite number >= 0, not {s!r}")
    return v


def build_parser():
    from lib import refsolvers

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instances", nargs="*", help="files, globs or directories")
    ap.add_argument("--solvers", default="highs,scip")
    ap.add_argument("--time-limit", type=float, default=600.0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=2,
                    help="concurrent solver processes (shared machine: keep <= 2)")
    ap.add_argument("--mem-limit", type=int, default=2048,
                    help="memory cap per solver process in MB (0 = none)")
    ap.add_argument("--rel-gap", type=gap_value, default=refsolvers.REL_GAP,
                    help="relative MIP gap the solvers stop at (HiGHS mip_rel_gap, SCIP limits/gap; "
                         "default 1e-9, or POPSO_REF_GAP)")
    ap.add_argument("--abs-gap", type=gap_value, default=refsolvers.ABS_GAP,
                    help="absolute MIP gap the solvers stop at (HiGHS mip_abs_gap, SCIP limits/absgap; "
                         "default 1e-9, or POPSO_REF_GAP)")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--update", action="store_true",
                    help="merge into an existing output file instead of replacing it")
    ap.add_argument("--recompute", action="store_true",
                    help="no solving: re-derive the consensus of the entries in --out (all, or "
                         "the instances named by the positional arguments) from their stored "
                         "per-solver results")
    ap.add_argument("--merge", nargs="+", metavar="FILE",
                    help="no solving: combine these result files of partial runs (each instance and "
                         "solver in one of them; the same time limit, threads, memory cap, gaps and "
                         "versions) into --out, judging every instance again")
    ap.add_argument("--note", help="with --merge: a line on how the parts were run, kept in the meta")
    ap.add_argument("--set", action="append", default=[],
                    help="instance list: a name in benchmarks/sets/ (e.g. miplib_benchmark) or a file "
                         "(as run.py --set); repeatable, combined with the positional arguments")
    ap.add_argument("--resume", action="store_true",
                    help="implies --update: skip (instance, solver) pairs whose result in --out comes "
                         "from a run with the same --time-limit, --threads and gaps (see the entry's "
                         "ref_runs); continues an interrupted run. The file is saved after every "
                         "instance")
    ap.add_argument("--worker", nargs=2, metavar=("SOLVER", "PATH"), help=argparse.SUPPRESS)
    ap.add_argument("--stats-worker", metavar="PATH", help=argparse.SUPPRESS)
    return ap


def solver_settings(solvers, time_limit, threads, mem_mb, rel_gap, abs_gap):
    """{solver: the options its solves set} (lib/refsolvers.py's settings)."""
    from lib import refsolvers
    return {s: refsolvers.settings(s, time_limit, threads, mem_mb, rel_gap, abs_gap) for s in solvers}


def run_done(run, time_limit, threads, rel_gap, abs_gap):
    """True if a ref_runs record is of a run with these options (records from before the gap options
    ran at 1e-9)."""
    return (run.get("time_limit") == time_limit and run.get("threads") == threads
            and run.get("rel_gap", 1e-9) == rel_gap and run.get("abs_gap", 1e-9) == abs_gap)


MERGE_KEYS = ("time_limit", "threads", "mem_limit_mb", "rel_gap", "abs_gap", "versions")


def merge(out_path, parts, note=None):
    """--merge: the instances of the result files `parts` in one file, each judged again. The parts must
    agree on MERGE_KEYS and the solvers' settings; an (instance, solver) pair found twice is an error."""
    from generators import lp_sanity

    metas, instances, where = [], {}, {}
    for p in parts:
        d = json.loads(Path(p).read_text())
        m = d.get("meta", {})
        if m.get("updates"):
            print(f"--merge: {p} was updated by later runs (meta.updates): merge the files of single runs",
                  file=sys.stderr)
            return 1
        metas.append((p, m))
        for n, e in d.get("instances", {}).items():
            if n not in instances:
                instances[n] = {k: v for k, v in e.items() if k not in ("solvers", "ref_runs")}
                instances[n]["solvers"] = {}
            for s, r in e.get("solvers", {}).items():
                if s in instances[n]["solvers"]:
                    print(f"--merge: {n} has a {s} result in {where[n, s]} and in {p}", file=sys.stderr)
                    return 1
                instances[n]["solvers"][s] = r
                where[n, s] = p
            if "ref_runs" in e:
                instances[n].setdefault("ref_runs", []).extend(e["ref_runs"])
    if not metas:
        return 1
    p0, m0 = metas[0]
    for p, m in metas[1:]:
        diff = [k for k in MERGE_KEYS if m.get(k) != m0.get(k)]
        diff += [f"settings of {s}" for s in set(m.get("settings", {})) & set(m0.get("settings", {}))
                 if m["settings"][s] != m0["settings"][s]]
        if diff:
            print(f"--merge: {p} and {p0} differ in {', '.join(diff)}", file=sys.stderr)
            return 1
    expected = lp_sanity.expected_by_instance()
    hand_only = lp_sanity.hand_derived_only_instances()
    solu = load_solu()
    for n, e in instances.items():
        sense = -1 if e.get("sense") == "max" else 1
        final, agree, notes = judge(n, e["solvers"], sense, expected, hand_only, solu)
        e.update({"status": final["status"], "objective": final["objective"], "bound": final["bound"],
                  "agree": agree, "notes": notes})
    settings = {}
    for _, m in metas:
        settings.update(m.get("settings", {}))
    meta = {"generated": min(m.get("generated", "") for _, m in metas),
            **{k: m0.get(k) for k in ("time_limit", "threads", "jobs", "mem_limit_mb", "rel_gap", "abs_gap")},
            "settings": dict(sorted(settings.items())), "versions": m0.get("versions"),
            "merged": {"date": dt.datetime.now().isoformat(timespec="seconds"), "parts": len(metas),
                       **({"note": note} if note else {})}}
    data = {"meta": meta, "instances": dict(sorted(instances.items()))}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=False) + "\n")
    tmp.replace(out_path)
    bad = {n: e for n, e in instances.items() if not e["agree"]}
    print(f"merged {len(metas)} file(s) into {out_path}: {len(instances)} instances; status counts: "
          + ", ".join(f"{k}={v}" for k, v in sorted(_count(e["status"] for e in instances.values()).items())))
    if bad:
        print(f"\n!!! {len(bad)} instance(s) with solver disagreement / verification problems:")
        for n, e in sorted(bad.items()):
            for line in e["notes"]:
                print(f"  {n}: {line}")
        return 2
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.stats_worker:
        stats_worker(args.stats_worker)
        return 0
    if args.worker:
        worker(args.worker[0], args.worker[1], args.time_limit, args.threads, args.mem_limit,
               args.rel_gap, args.abs_gap)
        return 0
    if args.recompute:
        return recompute(Path(args.out), {inst_name(Path(p)) for p in args.instances})
    if args.merge:
        return merge(Path(args.out), args.merge, args.note)
    localcap.refuse("reference.py", args.jobs, args.threads, sys.argv[1:] if argv is None else argv,
                    f"python3 tools/jobq.py submit -n <task>-reference --tags node --no-build -t {args.threads} -m 4096 -- "
                    "bash -c 'python3 benchmarks/reference.py {} --jobs 1 --out \"$POPSO_UNIT_OUT\"/reference.json'\n"
                    "(then --merge the file that tools/jobq.py result names)")

    from generators import lp_sanity
    expected = lp_sanity.expected_by_instance()
    hand_only = lp_sanity.hand_derived_only_instances()

    pats = list(args.instances)
    if args.set:
        from run import read_set
        set_files = [f for s in args.set for f in read_set(s)]
        missing = [str(f) for f in set_files if not f.exists()]
        if missing:
            print(f"{len(missing)} instance file(s) of the set are missing (benchmarks/miplib/download.py "
                  f"--benchmark?): {missing[:5]}", file=sys.stderr)
            return 1
        pats += [str(f) for f in set_files]
    files = expand(pats or [str(BENCH / "instances")])
    if not files:
        print("no instances found", file=sys.stderr)
        return 1
    solvers = [s.strip() for s in args.solvers.split(",") if s.strip()]
    from lib.refsolvers import available_solvers
    avail = available_solvers()
    missing = [s for s in solvers if s not in avail]
    if missing:
        print(f"warning: solvers not available, skipping: {missing}", file=sys.stderr)
        solvers = [s for s in solvers if s in avail]

    out_path = Path(args.out)
    update = args.update or args.resume
    data = {"meta": {}, "instances": {}}
    if update and out_path.exists():
        data = json.loads(out_path.read_text())

    def done_solvers(n):
        """Solvers whose result for n in --out comes from a run with this time limit, thread
        count and gaps (--resume skips them)."""
        e = data["instances"].get(n)
        if not e:
            return set()
        out = set()
        for r in e.get("ref_runs", []):
            if run_done(r, args.time_limit, args.threads, args.rel_gap, args.abs_gap):
                out |= set(r.get("solvers", [])) & set(e.get("solvers", {}))
        return out

    todo = {inst_name(f): (f, [s for s in solvers if not (args.resume and s in done_solvers(inst_name(f)))])
            for f in files}
    if args.resume:
        skipped = [n for n, (_, ss) in todo.items() if not ss]
        todo = {n: v for n, v in todo.items() if v[1]}
        print(f"--resume: {len(skipped)} of {len(files)} instance(s) already done in {out_path} "
              f"(time limit {args.time_limit:g}, threads {args.threads}, gaps {args.rel_gap:g} / "
              f"{args.abs_gap:g}), {len(todo)} to run", flush=True)
    tasks = [(n, s, f) for n, (f, ss) in todo.items() for s in ss]
    run_info = {"date": dt.date.today().isoformat(), "time_limit": args.time_limit,
                "threads": args.threads, "jobs": args.jobs, "mem_limit_mb": args.mem_limit,
                "rel_gap": args.rel_gap, "abs_gap": args.abs_gap}
    settings = solver_settings(solvers, args.time_limit, args.threads, args.mem_limit, args.rel_gap,
                               args.abs_gap)
    if update and data.get("meta", {}).get("generated"):
        # keep the meta of the full run; partial runs are recorded per entry (ref_runs)
        data["meta"].setdefault("updates", []).append(
            {**run_info, "solvers": solvers, "instances": len(todo), "settings": settings,
             "versions": versions(), **({"resume": True} if args.resume else {})})
    else:
        data["meta"] = {
            "generated": dt.datetime.now().isoformat(timespec="seconds"),
            "time_limit": args.time_limit,
            "threads": args.threads,
            "jobs": args.jobs,
            "mem_limit_mb": args.mem_limit,
            "rel_gap": args.rel_gap,
            "abs_gap": args.abs_gap,
            "settings": settings,
            "versions": versions(),
        }

    def save():
        # atomic: an interruption never leaves a torn file
        data["instances"] = dict(sorted(data["instances"].items()))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(out_path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=False) + "\n")
        tmp.replace(out_path)

    solu = load_solu()
    results = {n: {} for n in todo}
    models = {}

    def finish(n):
        """All solvers of n are done: judge and store the entry, save the file."""
        f, ss = todo[n]
        res = results[n]
        old = data["instances"].get(n) if update else None
        info = models.get(n)
        if info is None and old and "num_vars" in old:
            info = ({k: old[k] for k in ("num_vars", "num_cons", "num_nonzeros", "num_integers",
                                          "num_binaries", "sense", "num_semi", "num_sos",
                                          "num_indicators") if k in old},
                    -1 if old.get("sense") == "max" else 1)
        if info is None:
            info = model_info(f, args.mem_limit)
        st, sense = info
        if old:
            # merge: keep the other solvers' earlier results (e.g. SCIP run after HiGHS)
            res = {**old.get("solvers", {}), **res}
        final, agree, notes = judge(n, res, sense, expected, hand_only, solu)
        entry = {
            "file": repo_rel(f),
            **st,
            "status": final["status"],
            "objective": final["objective"],
            "bound": final["bound"],
            "agree": agree,
            "notes": notes,
            "solvers": {s: r for s, r in res.items() if "skipped" not in r},
        }
        if update or old:
            runs = list((old or {}).get("ref_runs", []))
            runs.append({**run_info, "solvers": [s_ for s_ in ss if s_ in results[n]]})
            entry["ref_runs"] = runs
        data["instances"][n] = entry
        save()

    print(f"{len(todo)} instances, {len(tasks)} solves ({solvers}) with {args.jobs} jobs, "
          f"time limit {args.time_limit:g}s, threads {args.threads}, relative gap {args.rel_gap:g}, "
          f"absolute gap {args.abs_gap:g}; results saved to {out_path} after every instance", flush=True)
    save()
    pending = {n: len(ss) for n, (_, ss) in todo.items()}
    ex = ThreadPoolExecutor(max_workers=args.jobs)
    signal.signal(signal.SIGTERM, _sigterm)
    try:
        futs = {ex.submit(run_task, s, f, args.time_limit, args.threads, args.mem_limit, args.rel_gap,
                          args.abs_gap): (n, s)
                for n, s, f in tasks}
        for fut in as_completed(futs):
            n, s = futs[fut]
            r = fut.result()
            m = r.pop("_model", None)
            if m:
                models[n] = (m["stats"], m["sense"])
            results[n][s] = r
            if "skipped" not in r:
                obj = r.get("objective")
                print(f"  {n:<40} {s:<7} {r['status']:<11} "
                      f"obj={obj if obj is not None else '-':<22} t={r['time']:.2f}s", flush=True)
            pending[n] -= 1
            if pending[n] == 0:
                finish(n)
    except KeyboardInterrupt:
        ex.shutdown(wait=False, cancel_futures=True)
        from lib.proc import kill_all
        kill_all()
        print(f"\ninterrupted; finished instances are saved in {out_path}; continue with the same "
              f"command plus --resume", file=sys.stderr)
        return 130
    ex.shutdown()

    names = set(todo)
    bad = {n: e for n, e in data["instances"].items() if n in names and not e["agree"]}
    print(f"\nwrote {out_path}")
    print(f"status counts: " + ", ".join(
        f"{k}={v}" for k, v in sorted(_count(e['status'] for n, e in data['instances'].items()
                                             if n in names).items())))
    if bad:
        print(f"\n!!! {len(bad)} instance(s) with solver disagreement / verification problems:")
        for n, e in bad.items():
            for note in e["notes"]:
                print(f"  {n}: {note}")
        return 2
    return 0


def _sigterm(signum, frame):
    raise KeyboardInterrupt


def _count(it):
    c = {}
    for x in it:
        c[x] = c.get(x, 0) + 1
    return c


if __name__ == "__main__":
    sys.exit(main())
