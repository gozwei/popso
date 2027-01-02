#!/usr/bin/env python3
"""popso, HiGHS and SCIP on one set of models at the same machine load, for the comparison published with a release.

    .venv/bin/python benchmarks/tools/release_compare.py run --set miplib_benchmark --solver build/popso -t 60 --out-dir D
    .venv/bin/python benchmarks/tools/release_compare.py table D                    # the tables of the runs in D again

A set is a list file (a path, or a name in benchmarks/sets/). Every run is on a shuffled copy of its model: rows and
columns in another order, all names replaced, every number the same (popso --write-anon, --anon-seed 1, 2, ...), so that
no solver gains from the order in which a model happens to be published. The three solvers get the same files: each run's
record has its copy's SHA-256, and the table says so when they differ. --copies is the number of copies popso runs on,
--ref-copies that of HiGHS and SCIP (default: as many).

All get the same time limit, threads, memory, relative gap and absolute gap. run.py runs popso and reference.py the other
two; the answers of all three are judged by the same rules (lib/verdict.py) against the same references, with the one
difference stated there: popso's points must hold within 1e-6 absolute, the others' relative to the size of the side.
Times: popso's is that of its whole process, with reading the file; HiGHS's and SCIP's that of the solve call alone.

`run` starts one run at a time, a model's three solvers one after the other. With --queue NAME (where the checkout has the
job queue, tools/jobq.py) every run is a unit of one timed job, the solvers mixed so that each has about the same runs of
the others beside it; popso is then the build of --popso-commit (say the release's tag). It submits the job and ends;
`table D` fetches what has finished. The same `run` command again does what is missing: runs without a record locally, or
under a new job name.

The tables: per solver, with its version and options, what it solved on each copy, its wrong answers and the cores it
used; for each pair, the models both, one and neither solved, and the ratio of the times with its 90% interval (shifted
geometric means, shift 1 s, an unsolved or wrong run at the time limit; a model's copies are averaged first; bootstrap
over the models). Exit status 1: a wrong or failed run of popso, a contradiction between one of its runs and another run
where no reference settles it, runs missing, or runs that do not belong together.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from itertools import combinations, takewhile
from pathlib import Path
from types import SimpleNamespace

BENCH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BENCH))

import ab  # noqa: E402
import reference  # noqa: E402
import run  # noqa: E402
from lib import localcap, refsolvers  # noqa: E402
from lib.proc import run_capped  # noqa: E402
from lib.solfile import MEMLIMIT  # noqa: E402

NAMES = {"popso": "popso", "highs": "HiGHS", "scip": "SCIP"}
SOLVED = (run.OK, run.NOREF)
FAILED = (run.ERROR, run.CRASH)
OPT_TOL = 1e-6  # as run.py's --opt-tol
CHUNK = 8  # models whose runs are mixed with each other in a queue job


# ---------------------------------------------------------------- one run (a unit)

def write_copy(popso, model, seed, dest):
    """The shuffled copy of a model; returns its SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [popso, str(model), "--write-anon", str(dest), "--anon-seed", str(seed)]
    with localcap.hold(1, shlex.join(cmd)), tempfile.TemporaryFile("w+") as log:
        rc, reason, _, _ = run_capped(cmd, 900, None, stdout=log, stderr=subprocess.STDOUT)
        log.seek(0)
        text = log.read()
    if rc != 0 or not dest.exists():
        raise SystemExit(f"{model}: no copy written ({reason or f'exit {rc}'}): {text.strip()[:300]}")
    return sha256(dest)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def sense_of(copy):
    """1 for a minimization, -1 for a maximization: from the head of a file that popso wrote."""
    with open(copy, encoding="utf-8", errors="replace") as f:
        return -1 if any(line.strip() == "MAX" for line in takewhile(lambda s: not s.startswith("ROWS"), f)) else 1


def point_of(r):
    """The objective of the point that the judge verified, None without one that holds (r: what run.classify says)."""
    return None if r.get("why") == "infeasible-point" else r.get("objective_recomputed")


def judge_reference(res, sense, ref, gap):
    """run.py's judgement of a result of reference.py: (class, message, verdict's details). The point was checked in the
    solve's own process, by the relative measure."""
    if res["status"] == "error":
        return run.ERROR, str(res.get("error", ""))[-300:], {}
    v = res.get("verify")
    point = v and SimpleNamespace(feasible=v["feasible"], objective=v["objective"], worst=v["worst"], nonfinite="",
                                  missing=0, to_dict=lambda: v)
    sol = SimpleNamespace(status=res["status"], raw_status=res.get("raw_status"), errors=[], values=bool(v),
                          objective=res.get("objective"))
    dual = (res["bound"], False) if res.get("bound") is not None else None
    cls, msg, details = run.classify(sense, point, sol, ref, SimpleNamespace(opt_tol=OPT_TOL, gap=gap),
                                     v and v.get("band"), dual)
    if sol.status == MEMLIMIT and cls == run.UNSOLVED:
        cls = MEMLIMIT
    return cls, msg, details


def popso_options(args):
    """What popso's runs have on their command line, as run.py puts it there."""
    words = shlex.split(args.popso)[1:]
    return shlex.join(words + ["--time-limit", f"{args.time_limit:g}", "--threads", str(args.threads), "--gap",
                               f"{args.gap:g}", "--mem-limit", str(args.mem_limit)])


def run_popso(args, copy, td):
    words = run.resolve_solver(args.popso)
    cmd = [sys.executable, str(BENCH / "run.py"), "--solver", shlex.join(words), "-t", f"{args.time_limit:g}",
           "--threads", str(args.threads), "-j", "1", "--mem-limit", str(args.mem_limit), "--gap", repr(args.gap),
           "--opt-tol", repr(OPT_TOL), "--reference", args.reference, "--miplib-solu", args.miplib_solu,
           "--out-dir", str(td / "out"), str(copy)]
    rc = subprocess.run(cmd).returncode
    files = list((td / "out").glob("*.json"))
    if len(files) != 1:
        raise SystemExit(f"run.py ended with {rc} and left no result")
    r = json.loads(files[0].read_text())["results"][0]
    said = subprocess.run([words[0], "--version"], capture_output=True, text=True).stdout.split()
    env = {k: v for k, v in sorted(os.environ.items()) if k.startswith("MILP_") and k != "MILP_CRASH_TRACE"}
    keep = ("status", "class", "message", "verdict", "why", "objective", "bound", "time", "cpu_time", "nodes",
            "peak_rss_mb", "max_viol", "abs_viol", "gap_open")
    return {**{k: r[k] for k in keep if k in r}, "point": point_of(r), "version": said[1] if len(said) > 1 else "?",
            "binary": sha256(shutil.which(words[0]) or words[0])[:12],
            "options": " ".join([f"{k}={v}" for k, v in env.items()] + [popso_options(args)])}


def run_reference(args, copy, td):
    cmd = [sys.executable, str(BENCH / "reference.py"), "--solvers", args.unit, "--time-limit", f"{args.time_limit:g}",
           "--threads", str(args.threads), "--jobs", "1", "--mem-limit", str(args.mem_limit), "--rel-gap",
           repr(args.gap), "--abs-gap", repr(args.abs_gap), "--out", str(td / "ref.json"), str(copy)]
    rc = subprocess.run(cmd).returncode
    if not (td / "ref.json").exists():
        raise SystemExit(f"reference.py ended with {rc} and left no result")
    d = json.loads((td / "ref.json").read_text())
    entry = d["instances"][run.inst_name(copy)]
    r = entry["solvers"][args.unit]
    ref = run.load_references(args.reference, args.miplib_solu).get(run.inst_name(copy))
    cls, msg, details = judge_reference(r, -1 if entry.get("sense") == "max" else 1, ref, args.gap)
    keep = ("status", "raw_status", "objective", "bound", "time", "cpu_time", "nodes", "peak_rss_mb", "thread_options",
            "verify")
    return {**{k: r[k] for k in keep if k in r}, "class": cls, "message": msg, "point": point_of(details),
            **{k: details[k] for k in ("verdict", "why", "gap_open") if k in details},
            "version": d["meta"]["versions"].get(args.unit, "?"),
            "options": ", ".join(f"{k}={v}" for k, v in d["meta"]["settings"][args.unit].items())}


def one(args):
    """One solver on one copy of one model: the unit of a queue job, and of a local run."""
    model = Path(args.model)
    with tempfile.TemporaryDirectory(dir=args.tmp) as td:
        td = Path(td)
        copy = td / "copy" / f"{run.inst_name(model)}.mps"  # (the name finds the references)
        sha = write_copy(run.resolve_solver(args.popso)[0], model, args.seed, copy)
        sense = sense_of(copy)
        started = time.time()
        rec = (run_popso if args.unit == "popso" else run_reference)(args, copy, td)
        ref = run.load_references(args.reference, args.miplib_solu).get(run.inst_name(model))
        rec = {"model": run.inst_name(model), "seed": args.seed, "solver": args.unit, "copy_sha256": sha, "sense": sense,
               "ref_status": ref and ref["status"], "ref_objective": ref and ref["objective"], **rec,
               "started": round(started, 3), "ended": round(time.time(), 3), "cpu": run.cpu_model(),
               "system": f"{platform.system()} {platform.machine()}", "cpu_count": os.cpu_count(), "judge": run.JUDGE}
    out = Path(args.out)
    part = out.with_name(out.name + ".part")
    part.write_text(json.dumps(rec, indent=1) + "\n")
    part.replace(out)
    print(f"{key(rec['model'], args.seed, args.unit)}: {rec['class']} {rec['status']} {rec['time']:.1f}s "
          f"{rec['message']}", flush=True)
    return 0


# ---------------------------------------------------------------- the plan and its runs

def key(model, seed, solver):
    return f"{model}-c{seed}-{solver}"


def order(models, kinds, chunk, seed=1):
    """[(model, kind)]: every model with every kind (solver, copy) once. The models are shuffled and cut into chunks; the
    runs of a chunk are shuffled among each other, a solver's later copies on models further on in the list (so a model's
    copies do not run at one time). Mixed like this each solver has about the same runs of the others beside it; strict
    turns do not give that, for a run then never has one of its own solver next to it."""
    models = sorted(models)
    rng = random.Random(seed)
    rng.shuffle(models)
    n, copies, out = len(models), max(c for _, c in kinds), []
    for a in range(0, n, chunk):
        at = range(a, min(n, a + chunk))
        mixed = [k for k in kinds for _ in at]
        rng.shuffle(mixed)
        turn = {k: iter(at) for k in kinds}
        for k in mixed:
            out.append((models[(next(turn[k]) + (k[1] - 1) * n // copies) % n], k))
    return out


def unit_args(args, model, seed, solver):
    return ["one", "--unit", solver, "--seed", str(seed), "-t", f"{args.time_limit:g}", "--threads", str(args.threads),
            "--mem-limit", str(args.mem_limit), "--gap", repr(args.gap), "--abs-gap", repr(args.abs_gap),
            "--reference", run.repo_rel(args.reference), "--miplib-solu", run.repo_rel(args.miplib_solu),
            run.repo_rel(model)]


def queue_units(args, todo, harness, popso):
    """The units of a queue job: todo = [(model file, seed, solver)], harness the commit whose benchmarks/ run them, popso
    the commit whose build is measured and writes the copies (12 digits each)."""
    options = "".join(" " + shlex.quote(w) for w in shlex.split(args.popso)[1:])
    mb = int(args.mem_limit * 1.25) + 384  # run.py's cap on popso, the largest of the three
    units = []
    for model, seed, solver in todo:
        cmd = (f"python3 benchmarks/tools/release_compare.py {shlex.join(unit_args(args, model, seed, solver))} "
               f'--popso "$POPSO_SRCROOT"{shlex.quote(f"/{popso}/build/popso{options}")} '
               '--tmp "$POPSO_UNIT_TMP" --out "$POPSO_UNIT_OUT/run.json"')
        units.append({"cmd": cmd, "threads": args.threads, "mb": mb, "hold": args.mem_limit, "sha": harness,
                      "needs": [(popso, "build")], "label": key(run.inst_name(model), seed, solver),
                      # the copy, the solve with the runners' own grace, reading and checking the largest models
                      "timeout": int(1.5 * args.time_limit) + 3000})
    return units


def queue_commits(args, files):
    """(tools/jobq.py, the harness's commit, popso's commit) of a queue job; ends the program where it cannot run."""
    jobq = run._jobq()
    if jobq is None:
        raise SystemExit("--queue: the job queue (tools/jobq.py) is not in this checkout")
    if Path(shlex.split(args.popso)[0]).as_posix() != "build/popso":
        raise SystemExit("--queue: the job runs the build of --popso-commit: --solver build/popso (plus options)")
    try:
        harness, popso = jobq.commit12("HEAD", cwd=run.REPO), jobq.commit12(args.popso_commit, cwd=run.REPO)
    except jobq.QueueError as e:
        raise SystemExit(f"--queue: {e}")
    tracked = set(subprocess.run(["git", "ls-tree", "-r", "--name-only", harness, "--", "benchmarks"], cwd=run.REPO,
                                 capture_output=True, text=True).stdout.splitlines())
    if subprocess.run(["git", "diff", "--quiet", harness, "--", "benchmarks"], cwd=run.REPO).returncode or \
            run.repo_rel(__file__) not in tracked:
        raise SystemExit("--queue: the units run the committed benchmarks/ of HEAD: commit the changes there first")
    away = [r for r in map(run.repo_rel, [*files, args.reference, args.miplib_solu])
            if r not in tracked and not r.startswith(run.DATA_DIRS)]
    if away:
        raise SystemExit(f"--queue: not in HEAD's tree nor a MIPLIB, QPLIB or CBLIB file: {', '.join(away[:5])}")
    return jobq, harness, popso


def fetch(out_dir, plan):
    """Copies the records of the plan's queue jobs that are not in out_dir yet; returns the jobs that have not ended."""
    if not plan.get("jobs"):
        return []
    jobq = run._jobq()
    if jobq is None:
        print("the job queue (tools/jobq.py) is not in this checkout: only the records fetched before", file=sys.stderr)
        return []
    active = []
    for job, keys in plan["jobs"].items():
        for i, k in enumerate(keys):
            unit, dest = jobq.unit_result(job, i), out_dir / f"{k}.json"
            src = unit["out"] / "run.json"
            if unit["exit"] is not None and src.exists() and not dest.exists():
                dest.write_text(src.read_text())
        ended = subprocess.run([sys.executable, str(run.REPO / "tools" / "jobq.py"), "ended", job],
                               capture_output=True).returncode
        active += [job] if ended == 1 else []
    return active


def read_plan(out_dir):
    try:
        return json.loads((out_dir / "plan.json").read_text())
    except OSError:
        raise SystemExit(f"{out_dir} has no plan.json: not a folder of `run`") from None


def write_plan(out_dir, plan):
    out_dir.mkdir(parents=True, exist_ok=True)
    part = out_dir / "plan.json.part"
    part.write_text(json.dumps(plan, indent=1) + "\n")
    part.replace(out_dir / "plan.json")


def run_all(args, argv):
    files = run.read_set(args.set)[:args.first]
    by_name = {run.inst_name(f): f for f in files}
    if len(by_name) != len(files) or not files:
        raise SystemExit(f"{args.set}: {'no model' if not files else 'two files of one name'}")
    missing = [run.repo_rel(f) for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(files)} models are not here: {', '.join(missing[:5])} ...")
    ref_copies = args.ref_copies or args.copies
    kinds = [(s, c) for s in args.solvers for c in range(1, (args.copies if s == "popso" else ref_copies) + 1)]
    out_dir = Path(args.out_dir)
    # the two options that popso must have in common with the others and that run.py does not pass
    args.popso = shlex.join(shlex.split(args.popso) + ["--abs-gap", f"{args.abs_gap:g}"])
    jobq = harness = popso = None
    if args.queue:
        jobq, harness, popso = queue_commits(args, files)
    else:
        lacking = set(args.solvers) - {"popso"} - set(refsolvers.available_solvers())
        if lacking:
            raise SystemExit(f"{sys.executable} has no {', '.join(NAMES[s] for s in sorted(lacking))}: "
                             "benchmarks/requirements.txt")
        localcap.refuse("release_compare.py", 1, args.threads, argv, "the same command with --queue <task>-<what>")
    plan = {"set": Path(args.set).name.removesuffix(".txt") + (f", the first {args.first}" if args.first else ""),
            "models": sorted(by_name), "solvers": args.solvers, "copies": args.copies, "ref_copies": ref_copies,
            "time_limit": args.time_limit, "threads": args.threads, "mem_limit_mb": args.mem_limit, "gap": args.gap,
            "abs_gap": args.abs_gap, "popso": run._strip_repo(args.popso), "popso_commit": popso,
            "references": [run.repo_rel(args.reference), run.repo_rel(args.miplib_solu)], "jobs": {}}
    if (out_dir / "plan.json").exists():
        old = read_plan(out_dir)
        other = [k for k in plan if k != "jobs" and old.get(k) != plan[k]]
        if other:
            raise SystemExit(f"{out_dir} belongs to another plan ({', '.join(other)} differ): another --out-dir")
        plan["jobs"] = old["jobs"]
        active = fetch(out_dir, plan)
        if active:
            raise SystemExit(f"the job {', '.join(active)} of {out_dir} has not ended")
    todo = [(by_name[m], c, s) for m, (s, c) in order(by_name, kinds, CHUNK if args.queue else 1)
            if not (out_dir / f"{key(m, c, s)}.json").exists()]
    print(f"{len(files)} models, {len(todo)} runs to do: "
          + ", ".join(f"{NAMES[s]} {n}" for s, n in Counter(s for _, _, s in todo).items())
          + f"; at most {len(todo) * args.time_limit / 3600:.1f} hours of solving one after the other", flush=True)
    if not todo:
        return table(out_dir)
    if args.queue:
        units = queue_units(args, todo, harness, popso)
        if args.dry_run:
            print(f"each unit holds {args.threads} threads and {args.mem_limit} MB (what fits a machine runs side by side)\n"
                  f"the first units: {', '.join(u['label'] for u in units[:12])}\nthe first one's command:\n"
                  f"{units[0]['cmd']}")
            return 0
        what = f"popso {args.popso_commit}, HiGHS, SCIP on {plan['set']}, -t {args.time_limit:g}, {len(units)} runs"
        write_plan(out_dir, plan)  # a folder that cannot be written ends it here, not with a job that no folder knows
        try:
            jobq.submit(units, args.queue, "timed", args.queue_prio, args.queue_tags, {"what": what})
        except jobq.QueueError as e:
            raise SystemExit(f"--queue: {e}")
        plan["jobs"][args.queue] = [u["label"] for u in units]
        write_plan(out_dir, plan)
        print(f"submitted {args.queue}; when it has ended: release_compare.py table {run._shown(out_dir)}")
        return 0
    if args.dry_run:
        print("in this order: " + ", ".join(key(run.inst_name(m), c, s) for m, c, s in todo))
        return 0
    write_plan(out_dir, plan)
    for m, c, s in todo:
        cmd = [sys.executable, str(Path(__file__).resolve()), *unit_args(args, m, c, s), "--popso", args.popso,
               "--out", str((out_dir / f"{key(run.inst_name(m), c, s)}.json").resolve())]
        # its last line; the runners' own summaries before it name stored times of HiGHS and SCIP, not this comparison's
        r = subprocess.run(cmd, cwd=run.REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode:
            print(f"{r.stdout}{key(run.inst_name(m), c, s)}: no result", file=sys.stderr, flush=True)
        else:
            print(r.stdout.splitlines()[-1], flush=True)
    print()
    return table(out_dir)


# ---------------------------------------------------------------- the tables

def solved(r):
    return r["class"] in SOLVED


def counted_time(r, limit):
    """The time a run counts with: its own when it solved the model, else the limit."""
    return min(r["time"], limit) if solved(r) else limit


def by_model(runs, solver):
    """{model: {copy: record}} of one solver; runs = {(model, copy, solver): record}."""
    out = {}
    for (m, c, s), r in runs.items():
        if s == solver:
            out.setdefault(m, {})[c] = r
    return out


def model_times(copies, limit):
    """{model: the shifted geometric mean of its copies' times}."""
    return {m: run.sgm([counted_time(r, limit) for r in rs.values()]) for m, rs in copies.items()}


def compare(runs, a, b, limit):
    """Solver a against solver b. The counts are of the runs on copies that both ran (a wrong answer is not solved); the
    ratio of their times, a / b, is over the models that both ran, each with all copies its solver ran."""
    ra, rb = by_model(runs, a), by_model(runs, b)
    models = sorted(set(ra) & set(rb))
    pairs = [(ra[m][c], rb[m][c]) for m in models for c in sorted(set(ra[m]) & set(rb[m]))]
    n = Counter((solved(x), solved(y)) for x, y in pairs)
    ta, tb = model_times(ra, limit), model_times(rb, limit)
    return {"models": len(models), "runs": len(pairs), "both": n[True, True], "only_a": n[True, False],
            "only_b": n[False, True], "neither": n[False, False],
            "wrong_a": sum(x["class"] == run.WRONG for x, _ in pairs),
            "wrong_b": sum(y["class"] == run.WRONG for _, y in pairs),
            # ab.py's ratio is the second of a pair over the first
            "ratio": ab.ratio_ci({m: (tb[m], ta[m]) for m in models}, models, random.Random(1)) if models else None}


def beside(runs):
    """{solver: {solver: how many of its runs ran beside a run of the first, on average over that run's time}}."""
    spans = [(r["started"], r["ended"], s) for (_, _, s), r in runs.items()]
    shared, total = {}, Counter()
    for i, (a, b, s) in enumerate(spans):
        total[s] += b - a
        mine = shared.setdefault(s, Counter())
        for j, (c, d, t) in enumerate(spans):
            if i != j and c < b and d > a:
                mine[t] += min(b, d) - max(a, c)
    return {s: {t: x / total[s] for t, x in mine.items()} for s, mine in shared.items() if total[s] > 0}


def proven(r):
    """Does the reference of a run's model prove its answer? Else run.py's judge can refute a claim, never confirm it."""
    return r["ref_status"] in (run.INFEASIBLE, run.UNBOUNDED) or (
        r["ref_status"] == run.OPTIMAL and r["ref_objective"] is not None)


def refuted(x, y):
    """What run x says that the verified point of run y excludes, None when there is nothing."""
    z = y.get("point")
    if z is None:
        return None
    if x["status"] == run.INFEASIBLE:
        return "claims infeasible"
    if x["status"] == run.OPTIMAL and run.better(x["sense"], z, x["objective"], OPT_TOL):
        return f"claims optimal {x['objective']}"
    if x.get("bound") is not None and run.bound_beyond(x["sense"], x["bound"], z, OPT_TOL):
        return f"says that nothing is better than {x['bound']} ({x['status']})"
    return None


def contradictions(runs):
    """[(line, the solvers in it)] of the models without a proven reference: runs, of one solver too, of which not all can
    be right. Each run is judged alone, so the counts do not have them. Runs that count as wrong or failed already are
    left out, and a run at a limit counts with its point and its bound."""
    out = []
    for m in sorted({m for (m, _, _), r in runs.items() if not proven(r)}):
        said = [(f"{NAMES[s]} (copy {c})", s, r)
                for (n, c, s), r in sorted(runs.items(), key=lambda x: (list(NAMES).index(x[0][2]), x[0][1]))
                if n == m and r["class"] not in (run.WRONG, *FAILED)]
        # the best point first: one line for each run that some point refutes
        by_point = sorted((x for x in said if x[2].get("point") is not None), key=lambda x: x[2]["sense"] * x[2]["point"])
        done = set()
        for who, s, x in said:
            for other, t, y in by_point:
                if x is not y and refuted(x, y):
                    out.append((f"{m}: {who} {refuted(x, y)}, but {other} has a point of {y['point']}", {s, t}))
                    done.add(who)
                    break
        claims = [x for x in said if x[0] not in done and x[2]["status"] not in run.NO_CLAIM]
        for (who, s, x), (other, t, y) in combinations(claims, 2):
            a, b = x["status"], y["status"]
            if not (run._compatible(a, b) or run._compatible(b, a)):
                out.append((f"{m}: {who} claims {a}, {other} {b}", {s, t}))
    return out


def grid(rows):
    """A Markdown table with its columns lined up; the first row is the head."""
    rows = [[str(c) for c in row] for row in rows]
    w = [max(map(len, col)) for col in zip(*rows)]
    lines = ["| " + " | ".join(c.ljust(k) for c, k in zip(row, w)) + " |" for row in rows]
    return [lines[0], "|" + "|".join("-" * (k + 2) for k in w) + "|", *lines[1:]]


def report(plan, runs):
    """(the lines to print, the number of things that make the exit status 1)."""
    limit, solvers = plan["time_limit"], [s for s in plan["solvers"] if any(k[2] == s for k in runs)]
    copies = {s: plan["copies"] if s == "popso" else plan["ref_copies"] for s in plan["solvers"]}
    bad = []
    said = {}  # solver -> its (version, options, build), one for all its runs
    for s in solvers:
        # popso's version alone does not tell a release from what main has since: the job's commit does, or the binary
        kinds = {(r["version"], r["options"], f" (commit {plan['popso_commit']})" if s == "popso" and
                  plan.get("popso_commit") else f" (binary {r['binary']})" if "binary" in r else "")
                 for k, r in runs.items() if k[2] == s}
        said[s] = sorted(kinds)[0]
        if len(kinds) > 1:
            bad.append(f"the runs of {NAMES[s]} are of {len(kinds)} versions or options: they are no one comparison")
    name = {s: f"{NAMES[s]} {said[s][0]}" for s in solvers}
    machines = sorted({f"{r['cpu']}, {r['cpu_count']} threads, {r['system']}" for r in runs.values()})
    judges = sorted({r["judge"] for r in runs.values()})
    for what, seen in (("kinds of machine", machines), ("versions of the judging rules", judges)):
        if len(seen) > 1:
            bad.append(f"the runs are of {len(seen)} {what}: {'; '.join(seen)}")
    shas = {}
    for (m, c, s), r in runs.items():
        shas.setdefault((m, c), set()).add(r["copy_sha256"])
    differ = [f"{m} (copy {c})" for (m, c), x in sorted(shas.items()) if len(x) > 1]
    if differ:
        bad.append(f"the solvers did not get the same file on {len(differ)} copies: {', '.join(differ[:5])}")
    want = [(m, c, s) for s in plan["solvers"] for c in range(1, copies[s] + 1) for m in plan["models"]]
    absent = [key(*k) for k in want if k not in runs]
    if absent:
        bad.append(f"{len(absent)} of {len(want)} runs have no result: {', '.join(absent[:5])}"
                   + (" ..." if len(absent) > 5 else ""))

    n = len(plan["models"])
    out = [f"{' / '.join(name[s] for s in solvers)} on {plan['set']} ({n} models)", "",
           "Every run is on a shuffled copy of its model (popso --write-anon, --anon-seed 1 to the number of copies: "
           + ", ".join(f"{NAMES[s]} {copies[s]}" for s in solvers) + "), the same files for all.",
           f"Limits of every run: {limit:g} s, {plan['threads']} threads, {plan['mem_limit_mb']} MB, relative gap "
           f"{plan['gap']:g}, absolute gap {plan['abs_gap']:g}.",
           f"Machine: {'; '.join(machines)}. Judged by the rules {', '.join(judges)} against "
           f"{' and '.join(plan['references'])}.", "Options:"]
    for s in solvers:
        single = " (its search has one thread, whatever the limit)" if s in refsolvers.SINGLE_THREADED else ""
        out.append(f"  {name[s]}{said[s][2]}: {said[s][1]}{single}")

    rows = [["solver", "solved on each copy", "wrong", "memory", "failed", "mean time", "cores at the limit"]]
    for s in solvers:
        rs = {k: r for k, r in runs.items() if k[2] == s}
        cls = Counter(r["class"] for r in rs.values())
        cores, _ = reference.cores_used(rs.values())
        per_copy = [sum(solved(r) for k, r in rs.items() if k[1] == c) for c in range(1, copies[s] + 1)]
        # a run stopped at a limit claims no answer: its point or its bound is wrong
        stopped = sum(r["class"] == run.WRONG and r["status"] in run.NO_CLAIM for r in rs.values())
        rows.append([name[s], " / ".join(map(str, per_copy)) + f" of {n}",
                     f"{cls[run.WRONG]}" + (f" ({stopped} at a limit)" if stopped else ""), cls[MEMLIMIT],
                     sum(cls[c] for c in FAILED), f"{run.sgm(list(model_times(by_model(runs, s), limit).values())):.2f} s",
                     f"{sum(cores) / len(cores):.2f} ({len(cores)} run{'s' * (len(cores) > 1)})" if cores else "-"])
    out += ["", *grid(rows), ""]

    rows = [["A / B", "runs", "both solved", "only A", "only B", "neither", "wrong A", "wrong B", "time A / B",
             "90% interval"]]
    for a, b in combinations(solvers, 2):
        d = compare(runs, a, b, limit)
        ratio = [f"{d['ratio'][0]:.3f}", f"{d['ratio'][1]:.3f} to {d['ratio'][2]:.3f}"] if d["ratio"] else ["-", "-"]
        rows.append([f"{name[a]} / {name[b]}", d["runs"], d["both"], d["only_a"], d["only_b"], d["neither"], d["wrong_a"],
                     d["wrong_b"], *ratio])
    if len(rows) > 1:
        out += [*grid(rows), "", "Below 1, A is faster. Runs: those on the copies that both ran. Times: shifted geometric "
                f"means (shift 1 s), a run that did not solve its model at {limit:g} s, a model's copies averaged first; "
                "the interval is a bootstrap over the models. popso's time has the reading of the file in it, the "
                "others' has not."]
    near = beside(runs)
    if any(x for mine in near.values() for x in mine.values()):
        out += ["Runs of this comparison beside a run, on average: " + "; ".join(
            f"{NAMES[s]} {sum(near[s].values()):.1f} ("
            + ", ".join(f"{near[s].get(t, 0.0):.1f} {NAMES[t]}" for t in solvers) + ")" for s in solvers if s in near) + "."]
    else:
        out += ["The runs went one at a time."]

    unproven = sorted({m for (m, _, _), r in runs.items() if not proven(r)})
    against = contradictions(runs)
    if unproven:
        out += [f"No proven reference for {len(unproven)} of the {n} models ({', '.join(unproven[:5])}"
                + (", ..." if len(unproven) > 5 else "") + "): an optimum claimed there counts as solved when its point "
                "holds and no known solution or bound refutes it."]
    if against:
        out += ["CONTRADICTIONS between runs on them, which the tables do not count as wrong:"]
        out += [f"  {line}" for line, _ in against]
    for cls, what in ((run.WRONG, "WRONG"), (MEMLIMIT, "memory"), (run.ERROR, "failed"), (run.CRASH, "died")):
        for (m, c, s), r in sorted(runs.items()):
            if r["class"] == cls:
                out.append(f"{what}: {name[s]} on {m}, copy {c} ({r['status']}): {' '.join(r['message'].split())}")
    ours = sum(k[2] == "popso" and r["class"] in (run.WRONG, *FAILED) for k, r in runs.items()) + sum(
        "popso" in involved for _, involved in against)
    out += [f"WARNING: {x}" for x in bad]
    return out, len(bad) + ours


def table(out_dir):
    plan = read_plan(out_dir)
    active = fetch(out_dir, plan)
    keys = {key(m, c, s): (m, c, s) for m in plan["models"] for s in plan["solvers"]
            for c in range(1, max(plan["copies"], plan["ref_copies"]) + 1)}
    runs = {k: json.loads((out_dir / f"{f}.json").read_text()) for f, k in keys.items()
            if (out_dir / f"{f}.json").exists()}
    if active:
        print(f"the job {', '.join(active)} has not ended: these are its first {len(runs)} runs\n")
    if not runs:
        raise SystemExit(f"{out_dir}: no run has a result yet")
    lines, bad = report(plan, runs)
    print("\n".join(lines))
    return 1 if bad else 0


# ---------------------------------------------------------------- main

def count(s):
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError("a number above 0")
    return n


def solver_list(s):
    got = [x for x in s.split(",") if x]
    if not got or len(set(got)) != len(got) or not set(got) <= set(NAMES):
        raise argparse.ArgumentTypeError(f"a comma list of {', '.join(NAMES)}")
    return [x for x in NAMES if x in got]


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)

    def limits(p):
        p.add_argument("-t", "--time-limit", type=float, default=60.0, help="seconds a run may take (default 60)")
        p.add_argument("--threads", type=count, default=4, help="(default 4; SCIP's search has one)")
        p.add_argument("--mem-limit", type=count, default=8192, help="MB (default 8192)")
        p.add_argument("--gap", type=reference.gap_value, default=1e-6, help="relative gap of all (default 1e-6)")
        p.add_argument("--abs-gap", type=reference.gap_value, default=1e-9, help="absolute gap of all (default 1e-9)")
        p.add_argument("--reference", default=str(BENCH / "reference" / "solutions.json"))
        p.add_argument("--miplib-solu", default=str(BENCH / "reference" / "miplib_solu.json"))
    p = sub.add_parser("run", help="run the solvers on a set and print the tables")
    p.add_argument("--set", required=True, help="a list file, or its name in benchmarks/sets/")
    p.add_argument("--first", type=count, metavar="N", help="only the first N models of the list")
    p.add_argument("--solver", dest="popso", default="build/popso", help="popso's binary, with options if any")
    p.add_argument("--solvers", type=solver_list, default=list(NAMES), help="(default popso,highs,scip)")
    p.add_argument("--copies", type=count, default=1, help="shuffled copies of each model for popso (default 1)")
    p.add_argument("--ref-copies", type=count, help="the same for HiGHS and SCIP: the first ones (default --copies)")
    limits(p)
    p.add_argument("--out-dir", required=True, help="the folder of the records; runs that are in it are not done again")
    p.add_argument("--dry-run", action="store_true", help="print what would run, and end")
    p.add_argument("--queue", metavar="NAME", help="submit the runs as this timed job of the job queue, and end")
    p.add_argument("--popso-commit", default="HEAD", help="--queue: the commit or tag whose build runs (default HEAD)")
    p.add_argument("--queue-prio", default="background", choices=["now", "normal", "background"])
    p.add_argument("--queue-tags", type=lambda s: [t for t in s.split(",") if t], default=[],
                   help="comma list of machine tags the units need")
    p = sub.add_parser("table", help="print the tables of a folder of runs (fetches a queue job's first)")
    p.add_argument("out_dir", type=Path)
    p = sub.add_parser("one", help="one run (what `run` starts)")
    p.add_argument("--unit", required=True, choices=list(NAMES))
    p.add_argument("--seed", type=count, required=True)
    p.add_argument("--popso", required=True)
    limits(p)
    p.add_argument("--tmp", help="the folder for the copy (default: the system's)")
    p.add_argument("--out", required=True)
    p.add_argument("model")
    return ap


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(argv)
    if args.what == "one":
        return one(args)
    return run_all(args, argv) if args.what == "run" else table(args.out_dir)


if __name__ == "__main__":
    sys.exit(main())
