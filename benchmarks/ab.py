#!/usr/bin/env python3
"""A/B comparison of two solver builds over several random seeds.

Runs benchmarks/run.py for build A and build B (interleaved per seed, so slow
drifts in machine load affect both; A first on odd-numbered seeds of the list, B first
on the others), then reports:
  * wrong answers per side (a wrong answer in either arm fails the comparison: "NOT A PASS" on the verdict line and
    exit code 1), and beside them the runs in band (a verified point better than the reference, lib/verdict.py: solved,
    no failure, but named at the end),
  * runs that died per side ("CRASH n": a signal or an exit code the solver does not document; counted as unsolved
    in the times, but listed by arm, instance and seed, and like a wrong answer no pass, in either arm; T-0120),
  * invalid runs per side ("INVALID n", T-0686: nothing was judged, as the verifier failed, the run left no readable
    .sol or was killed past its limit, its queue unit came back without a result, or only the other arm has a record):
    listed, and no pass either. A pair with a wrong or an invalid arm says nothing about speed: it counts at a ratio
    of exactly 1 and the summary names it ("without a verdict on speed"),
  * "gap open n" per side (T-0686): runs that claim OPTIMAL and are right by the reference, with the requested gap open
    to the bound they report (run.py): solved and no failure, counted so that they cannot grow unseen,
  * "numeric point off n" per side (T-0710): runs that end NUMERIC with a point that misses the model (run.py): unsolved
    and no failure, counted for the same reason,
  * solved counts,
  * shifted geometric mean time (shift 1 s, unsolved = time limit) per side,
  * the speed ratio B/A with a 90% bootstrap confidence interval over instances,
  * per-family ratios and the instances with the largest changes;
  * with --bounds, also what the sides reached at the time limit on the instances the times do not see (unsolved
    in every run of both sides; solved by one side only): final gap and the dual bound's distance to the reference
    objective per side, B better / worse / equal, and the largest moves (run.py records each run's final bound).

Usage:
  .venv/bin/python benchmarks/ab.py --a build-base/popso --b build/popso --seeds 1,2,3 --sizes small,medium -t 60
  .venv/bin/python benchmarks/ab.py --a build/popso --b build/popso --b-args "--deterministic" ...
  .venv/bin/python benchmarks/ab.py --a build/popso --b build/popso --b-env MILP_X=1 --det --more-seeds 2 ...
  .venv/bin/python benchmarks/ab.py --pool first.json repeat.json   (finished comparisons' --out files on other
      seeds, pooled into one over all their seeds; see pool_jobs. Refused, exit code 2, when they are not one
      comparison: other revisions, options, limits, judge or models, times from another kind of machine, a seed in two
      of them, or one of these not on record; see pool_refusal)

Extra arguments for each side go in --a-args / --b-args. Instance selection
options (--sizes, --families, --max-size, positional globs, --miplib, --set) are
forwarded to run.py.

With -j > 1 all sides and seeds run at once and share one pool of -j x --threads threads and
-j x --mem-limit MB (slots.py; the machine load stays as with one run.py -j at a time), so the
machine does not idle while one run's last instances finish. A pool given in POPSO_SLOTS (the
benchmark server's queue sets one for all jobs) is used instead. --sequential: one run at a time.

--det: both arms run in deterministic mode (--deterministic), where a run's counts are reproducible. Per instance
and seed the pair is "untouched" when both arms solved it with the same status, nodes, LP iterations and objective,
and the same presolved size and root bound (the switch did not act there: the pair counts at a ratio of exactly 1,
its two times replaced by their mean, and needs no further seed), "unsolved" when neither arm solved it (both at
the time limit: ratio 1 as in any comparison; counts that stop with the clock cannot show whether the switch
acted), else "changed". With --work-limit W both arms stop at the work count W instead (popso --work-limit, a
function of the computation, not of the clock; the time limit stays as a safety net), and a pair at the work limit
in both arms is compared like a solved one: untouched with the same counts, work and final bound, else changed (its
times count as the limit), unless an arm stopped at the root's end (unsolved: a root runs without a work test, and
its clock caps can shape a long one). A pair where an arm stopped at the memory limit ("memory": on popso's counted
heap, where about 2 MB still depend on the run, or at the resident size: the safety net "Memory limit by resident
size", or killed above the RSS cap) can differ between runs and machines without the switch acting: counted like an
unsolved pair and named apart, not as changed (T-0063). A stop at the work limit after
the time limit counts as the clock's (the
work limit is tested only at the root's end and between rounds of the tree). The summary gives the classes, where the
arms part (presolved size, root bound or later), the ratio B/A over the changed instances and over all (untouched
at exactly 1) of the time and of the count-based costs (the work count where the runs printed it, LP iterations,
nodes: not affected by the machine's load; the last two are blind to presolve, heuristics and separation),
the changed instances and those solved by one arm only. --more-seeds N then runs N further seeds only on the
instances changed under --seeds (default with --det: seed 1); --check-untouched K adds a random sample of K
untouched ones to test that they stay untouched. A screen in default mode still decides a default; this is the
quick first look (which instances the switch touches, and in which direction).

--a-cache DIR keeps each seed's A results there and reuses them in later comparisons with the same A (same
binary contents or --a-key, arguments, environment, seed, limits and instance selection), so a second idea
tested against the same baseline runs only its B side. A reused baseline did not run alongside B: the machine
load may differ, so this is for screening; the comparison that decides a default runs both sides (no cache).
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BENCH = Path(__file__).resolve().parent
RUN = BENCH / "run.py"
sys.path.insert(0, str(BENCH))
from lib import localcap  # noqa: E402
from lib.primal import pgap as primal_gap  # noqa: E402
from lib.proc import crash_of  # noqa: E402
from lib.verdict import IN_BAND, JUDGE  # noqa: E402
from run import resolve_solver  # noqa: E402


def crash_msg(r):
    """The message of a run that died (T-0120), else None: run.py's class CRASH, or a run recorded by an older run.py
    (class "error", a signal or an undocumented exit code in its returncode: a unit runs the run.py of the queue's
    commit, a cached baseline may be older). A queue unit that came back without a result is not one (its returncode
    is the unit's, not the solver's)."""
    if r.get("class") == "CRASH":
        return r.get("message") or "died"
    if r.get("class") == "error" and not str(r.get("message", "")).startswith(NO_RESULT):
        c = crash_of(r.get("returncode"))
        if c:
            return f"died: {c} (recorded as an error: {r.get('message', '')})"
    return None


def invalid_msg(r):
    """The message of a run that left nothing to judge (T-0686), else None: run.py's class error (the verifier failed,
    no .sol or one that cannot be read, killed past its limit, a queue unit without a result), but for one that died
    (crash_msg)."""
    if r.get("class") == "error" and not crash_msg(r):
        return r.get("message") or "error"
    return None


def void_pair(ra, rb):
    """Does the pair say nothing about speed (T-0686): an arm's record missing (None), its answer wrong, or invalid."""
    return any(r is None or r.get("class") == "WRONG" or invalid_msg(r) is not None for r in (ra, rb))


def cache_file(solver, extra, seed, args, env_extra):
    """Where --a-cache keeps this A run (None without the option)."""
    if not args.a_cache:
        return None
    ident = args.a_key or hashlib.sha256(Path(solver).read_bytes()).hexdigest()
    sets = []
    for st in args.set:  # by content: a set file may change under the same name
        p = next((q for q in (Path(st), BENCH / "sets" / f"{st}.txt") if q.is_file()), None)
        sets.append(hashlib.sha256(p.read_bytes()).hexdigest() if p else st)
    items = [ident, extra, env_extra, seed, args.time_limit, args.threads, args.jobs, args.mem_limit, args.gap,
             args.sizes, args.families, args.max_size, args.miplib, args.primal, sets, args.starts,
             args.instances, os.environ.get("POPSO_SLOTS", "").partition(":")[2]]
    if args.work_limit is not None:  # only when given: the keys of the caches before the option stay
        items.append(["work_limit", args.work_limit])
    key = json.dumps(items)
    return Path(args.a_cache).expanduser() / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".json")


def run_side(solver, extra, seed, args, label, env_extra="", pair=None):
    cached = cache_file(solver, extra, seed, args, env_extra) if label == "A" else None
    if cached and cached.is_file():
        res = json.loads(cached.read_text())
        # Both arms are judged by one version of the rules (lib/verdict.py): a baseline judged by another runs again.
        # --bounds: one saved before run.py recorded the final bound would count as "no bound": the same.
        if res["meta"].get("judge") != JUDGE:
            print(f"[ab] {label} seed {seed}: {cached} was judged by other rules (lib/verdict.py): run again",
                  flush=True)
        elif not args.bounds or all("bound" in r for r in res["results"]):
            print(f"[ab] {label} seed {seed}: reused from {cached}", flush=True)
            return res
    cmd = [sys.executable, str(RUN), "--solver", f"{solver} --seed {seed} {extra}".strip(),
           "-t", str(args.time_limit), "--threads", str(args.threads), "-j", str(args.jobs),
           "--mem-limit", str(args.mem_limit), "--gap", str(args.gap), "--tag", f"ab-{label}-s{seed}"]
    if args.work_limit is not None:
        cmd += ["--work-limit", f"{args.work_limit:.15g}"]
    for opt in ("sizes", "families", "max_size"):
        v = getattr(args, opt)
        if v:
            cmd += ["--" + opt.replace("_", "-"), v]
    if args.miplib:
        cmd.append("--miplib")
    if args.keep_logs:
        cmd.append("--keep-sols")
    if args.primal:
        cmd.append("--trace")
    for st in args.set:
        cmd += ["--set", st]
    if pair:
        cmd += ["--pair", pair, "--pair-side", label]
    starts = args.starts or (args.b_starts if label == "B" else None)
    if starts:
        cmd += ["--starts", starts]
    cmd += args.instances
    print(f"[ab] {label} seed {seed}: {' '.join(cmd[2:5])} ...", flush=True)
    env = dict(os.environ)
    for kv in env_extra.split():
        k, _, v = kv.partition("=")
        env[k] = v
    out = subprocess.run(cmd, capture_output=True, text=True, env=env)
    m = re.search(r"^results: (.+\.json)$", out.stdout, re.M)
    if not m:
        sys.stderr.write(out.stdout[-3000:] + out.stderr[-3000:])
        raise SystemExit(f"[ab] run.py failed for {label} seed {seed}")
    text = Path(m.group(1)).read_text()
    if cached:
        cached.parent.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(text)
        tmp.replace(cached)
    return json.loads(text)


def make_plan(seeds, args, k0=0):
    """The runs of `seeds` (both sides each): [(seed, (side, solver, extra args, env))]; k0 = index of the first seed
    among all of the comparison's seeds."""
    plan = []
    for k, seed in enumerate(seeds, k0):
        sides = [("A", args.a, args.a_args, args.a_env), ("B", args.b, args.b_args, args.b_env)]
        # Alternate which side runs first: an A/A run on the 12-core server (12 parallel jobs, A always first)
        # came out 0.958 [0.925, 0.991], the second run of each seed faster (warm file cache, clocks).
        if k % 2 == 1:
            sides.reverse()
        plan += [(seed, side) for side in sides]
    return plan


def run_plan_queue(plan, args):
    """--queue: the plan's runs as units of the job queue (tools/jobq.py), one per seed and instance with both arms
    in it: on one machine, side by side (run.py --pair), each arm with its commit's build and the harness's run.py
    (this checkout's commit). The run.py results per plan entry, as run_plan gives them."""
    sys.path.insert(0, str(BENCH.parent / "tools"))
    try:
        import jobq
    except ImportError:
        raise SystemExit("[ab] --queue: the job queue (tools/jobq.py) is not in this checkout")
    finally:
        sys.path.pop(0)
    repo = BENCH.parent
    try:
        harness = jobq.commit12("HEAD", cwd=repo)
        arms = {"A": (jobq.commit12(args.a_commit, cwd=repo), queue_build(args.a)),
                "B": (jobq.commit12(args.b_commit, cwd=repo), queue_build(args.b))}
    except jobq.QueueError as e:
        raise SystemExit(f"[ab] --queue: {e}")
    args.a_commit, args.b_commit = arms["A"][0], arms["B"][0]  # for --out (and --more-seeds): not a name that moves
    if subprocess.run(["git", "diff", "--quiet", harness, "--", "benchmarks/run.py", "benchmarks/lib"],
                      cwd=repo).returncode:
        print(f"[ab] WARNING: the units run {harness[:7]}'s committed run.py; the local changes are not in it",
              flush=True)
    sel = []
    for opt in ("sizes", "families", "max_size"):
        if getattr(args, opt):
            sel += ["--" + opt.replace("_", "-"), getattr(args, opt)]
    sel += ["--miplib"] if args.miplib else []
    for st in args.set:
        sel += ["--set", st]
    out = subprocess.run([sys.executable, str(RUN), "--list"] + sel + args.instances, capture_output=True, text=True)
    if out.returncode:
        raise SystemExit(f"[ab] --queue: run.py --list failed: {out.stderr.strip()}")
    files = [ln for ln in out.stdout.splitlines() if ln.strip()]  # one path per line (paths may have spaces)
    tracked = set(subprocess.run(["git", "ls-tree", "-r", "--name-only", harness, "--", "benchmarks"], cwd=repo,
                                 capture_output=True, text=True).stdout.split())
    for f in files:
        if f not in tracked and not f.startswith(("benchmarks/miplib/", "benchmarks/qplib/", "benchmarks/cblib/")):
            raise SystemExit(f"[ab] --queue: {f} is not in {harness[:7]}'s tree (nor a MIPLIB, QPLIB or CBLIB file)")
    seeds = list(dict.fromkeys(seed for seed, _ in plan))
    sides = {(seed, side[0]): side for seed, side in plan}
    per_arm_mb = int(math.ceil(args.mem_limit * 1.25)) + 384
    grace = max(10.0, 0.2 * args.time_limit)
    needs = list(dict.fromkeys(arms.values()))
    # --queue-serial: the arms one after the other (A, then B), the unit's threads and memory one arm's (jobq.SERIAL
    # marks it: declare_memory takes the larger arm's peak, not the sum); its time limit covers both
    serial = bool(getattr(args, "queue_serial", False))
    together = 1 if serial else 2
    units, keys = [], []
    for seed in seeds:
        for f in files:
            parts = ([jobq.SERIAL] if serial else []) + [
                'mkdir -p "$POPSO_UNIT_OUT/A" "$POPSO_UNIT_OUT/B" "$POPSO_UNIT_TMP/pair"']
            for label in ("A", "B"):
                _, _, extra, env = sides[(seed, label)]
                sha, bdir = arms[label]
                solver = '"$POPSO_SRCROOT"' + shlex.quote(f"/{sha}/{bdir}/popso --seed {seed} {extra}".strip())
                cmd = (["env"] + [shlex.quote(kv) for kv in env.split()] if env.split() else []) + [
                    "python3", "benchmarks/run.py", "--solver", solver, "-t", shlex.quote(str(args.time_limit)),
                    "--threads", str(args.threads), "-j", "1", "--mem-limit", str(args.mem_limit),
                    "--gap", shlex.quote(str(args.gap))]
                cmd += [] if serial else ["--pair", '"$POPSO_UNIT_TMP/pair"', "--pair-side", label]
                cmd += ["--out-dir", f'"$POPSO_UNIT_OUT/{label}"', "--tag", f'"$POPSO_NODE_JOB-{label}"']
                cmd += ["--trace"] if args.primal else []
                if args.work_limit is not None:  # (as run_side; before T-0131 the queued arms ran without it)
                    cmd += ["--work-limit", f"{args.work_limit:.15g}"]
                # (" ; ": a word of its own, where jobq.unit_runs ends the run's arguments)
                parts.append(" ".join(cmd + [shlex.quote(f)]) + (f" ; {label.lower()}=$?" if serial else
                                                                 f" & p{label}=$!"))
            parts.append(("" if serial else "wait $pA; a=$?; wait $pB; b=$?; ")
                         + "echo \"node_run: arms exit A $a, B $b\"; exit $(( a > b ? a : b ))")
            units.append({"cmd": "\n".join(parts), "threads": together * args.threads, "mb": together * per_arm_mb,
                          "timeout": (2 if serial else 1) * (args.time_limit + grace) + 900 + 180, "sha": harness,
                          "needs": needs, "label": f"{Path(f).name} s{seed}",
                          "hold": together * args.mem_limit if args.mem_limit else None})
            keys.append((seed, f))
    args.queue_jobs = getattr(args, "queue_jobs", 0) + 1  # --more-seeds: a second job
    sp = f"s{seeds[0]}" + (f"-{seeds[-1]}" if len(seeds) > 1 else "")
    name = (args.queue_name + (f"-{args.queue_jobs}" if args.queue_jobs > 1 else "") if args.queue_name else
            f"ab-{arms['A'][0][:7]}-{arms['B'][0][:7]}-{time.strftime('%Y%m%d-%H%M%S')}-{sp}")
    tags = [t for t in args.queue_tags.split(",") if t]
    again = {"cls": args.queue_class, "prio": args.queue_prio, "tags": tags, "machine": args.queue_machine,
             "info": {"what": f"ab.py {len(files)} instance(s) x {len(seeds)} seed(s), -t {args.time_limit:g}"}}
    # a pair's memory from the recorded peaks of its instance (untimed classes; tools/jobq.py, declare_memory)
    full = None
    if not args.queue_full_mem:
        full, rep = jobq.declare_memory(units, args.queue_class, tags, args.queue_machine)
        for ln in jobq.declaration_lines(units, full, rep, tags, "pair"):
            print(f"[ab] {ln}", flush=True)
    if args.queue_dry_run:
        print(f"[ab] --queue-dry-run: the job {name} would have these {len(units)} pairs "
              f"({args.queue_class}, {args.queue_prio}, tags {','.join(tags) or '-'}):", flush=True)
        for i, u in enumerate(units):
            was = int(full[i]["mb"]) if full else int(u["mb"])
            print(f"[ab]   #{i:<4} {u['label']:<36} threads {u['threads']:>2}  mb {u['mb']:>6}"
                  + (f" (full {was})" if was != u["mb"] else " (full)") + f"  hold {u.get('hold')}", flush=True)
        if units:
            print("[ab] the first pair's command:\n" + units[0]["cmd"], flush=True)
        raise SystemExit(0)
    try:
        attached = args.queue_attach and jobq.same_job(name, units)
        if not attached:
            jobq.submit(units, name, **again)
    except jobq.QueueError as e:
        raise SystemExit(f"[ab] --queue: {e}")
    print(f"[ab] queue job {name}{' (attached: it was queued already)' if attached else ''}: "
          f"{len(units)} pairs ({len(files)} instances x seeds {','.join(map(str, seeds))}; "
          f"A {arms['A'][0][:7]} {arms['A'][1]}, B {arms['B'][0][:7]} {arms['B'][1]}; tools/jobq.py status)",
          flush=True)
    got, metas = {}, defaultdict(list)

    def on_unit(u):
        seed, f = keys[u["idx"]]
        for label in ("A", "B"):
            js = sorted((Path(u["out"]) / label).glob("*.json")) if u["exit"] is not None else []
            rec = None
            if js:
                d = json.loads(js[-1].read_text())
                rec = d["results"][0] if d.get("results") else None
                if rec is not None:
                    metas[(seed, label)].append(d["meta"])
            if rec is None and u["exit"] is None and jobq.is_skipped(u.get("note")):
                # left out by tools/many_cut.py (T-0340): the pair counts at a ratio of exactly 1 (main)
                rec = {"instance": run_inst_name(f), "file": f, "time": 0.0, "class": "skipped", "status": None,
                       "objective": None, "returncode": None, "message": u["note"]}
            if rec is None:
                why = "cancelled" if u["exit"] is None else f"exit {u['exit']}"
                rec = {"instance": run_inst_name(f), "file": f, "time": 0.0, "class": "error", "status": None,
                       "objective": None, "returncode": u["exit"],
                       "message": f"{NO_RESULT} ({why}; tools/jobq.py log "
                                  + (f"{u['retry']} 0" if u.get("retry") else f"{name} {u['idx']}") + ")"}
            rec["machine"] = u["machine"]
            got[(seed, label, f)] = rec

    def progress(n):
        print(f"[ab] queue: {n['done']} of {len(units)} pairs done, {n['running']} running, "
              f"{n['waiting'] + n['sent']} waiting", flush=True)
    try:  # a pair stopped over a lowered declaration runs again in full (job <name>-m<idx>): its result counts
        final = jobq.collect(name, on_unit, progress=progress, full=full, again=again)
    except BaseException:
        jobq.cancel(name)
        print(f"[ab] queue job {name} cancelled", flush=True)
        raise
    if final != "done":
        raise SystemExit(f"[ab] queue job {name} {final}")
    bad = [r for r in got.values() if r["class"] == "error" and r["message"].startswith(NO_RESULT)]
    if bad:
        print(f"[ab] WARNING: {len(bad)} run(s) came back without a result, counted as errors: "
              + ", ".join(sorted({r['instance'] for r in bad})[:10]), flush=True)
    return [{"results": [got[(seed, side[0], f)] for f in files], "metas": metas[(seed, side[0])]}
            for seed, side in plan]


def queue_build(solver):
    """--queue: the build directory an arm's --a / --b names (the commit's own build/ or build-t/)."""
    words = solver.split()
    if len(words) != 1 or Path(words[0]).as_posix().removeprefix("./") not in ("build/popso", "build-t/popso"):
        raise SystemExit("[ab] --queue: --a and --b name the commits' own builds: build/popso or build-t/popso "
                         "(the commits are --a-commit and --b-commit; arguments go in --a-args / --b-args)")
    return Path(words[0]).as_posix().removeprefix("./").split("/")[0]


def run_inst_name(f):
    n = Path(f).name
    for ext in (".mps.gz", ".mps"):
        if n.endswith(ext):
            return n[: -len(ext)]
    return Path(f).stem


def run_plan(plan, args):
    """Runs the plan (make_plan): its run.py results, in the plan's order."""
    if args.queue:
        return run_plan_queue(plan, args)
    localcap.refuse("ab.py", args.jobs, args.threads, sys.argv[1:],
                    "python3 benchmarks/ab.py --queue --queue-name <task>-<what> --queue-tags node "
                    "--a-commit <A> --b-commit <B> {}")
    if args.jobs > 1 and not args.sequential:
        # All runs at once over one pool (slots.py): each run.py would otherwise idle down to its last instances
        # before the next one starts (on the 12-job server, minutes per run).
        pool = pdir = None
        if not os.environ.get("POPSO_SLOTS"):
            pool = tempfile.mkdtemp(prefix="ab-slots-", dir=BENCH / "results")
            os.environ["POPSO_SLOTS"] = f"{pool}:{args.jobs * args.threads}:{args.jobs * args.mem_limit}"
        try:
            with ThreadPoolExecutor(max_workers=len(plan)) as ex:
                # Paired: the two sides' runs of one instance and seed wait for each other before they take a
                # slot (run.py --pair), so both run under the same load. Not with a cached A side.
                pdir = None if args.a_cache else tempfile.mkdtemp(prefix="ab-pair-", dir=BENCH / "results")
                futs = [ex.submit(run_side, solver, extra, seed, args, side, env,
                                  os.path.join(pdir, f"s{seed}") if pdir else None)
                        for seed, (side, solver, extra, env) in plan]
                return [f.result() for f in futs]
        finally:
            if pdir:
                shutil.rmtree(pdir, ignore_errors=True)
            if pool:
                shutil.rmtree(pool, ignore_errors=True)
                del os.environ["POPSO_SLOTS"]  # the next plan (--more-seeds) makes its own
    return [run_side(solver, extra, seed, args, side, env) for seed, (side, solver, extra, env) in plan]


def family(name):
    return name.split("_")[0] if "_" in name else name


def sgm(times, shift=1.0):
    return math.exp(sum(math.log(t + shift) for t in times) / len(times)) - shift


def ratio_ci(per, names, rng):
    """The ratio B/A of the shifted geomeans over `names` (per[n] = (A, B), each a shifted geomean over seeds) and
    its 90% bootstrap interval over instances: (ratio, lo, hi)."""
    ga, gb = sgm([per[n][0] for n in names]), sgm([per[n][1] for n in names])
    ratio = (gb + 1) / (ga + 1)  # ratio of shifted geomeans
    boots = []
    for _ in range(2000):
        sample = [rng.choice(names) for _ in names]
        ba = sgm([per[n][0] for n in sample])
        bb = sgm([per[n][1] for n in sample])
        boots.append((bb + 1) / (ba + 1))
    boots.sort()
    return ratio, boots[int(0.05 * len(boots))], boots[int(0.95 * len(boots))]


def machine_report(runs, names, limit, ratios=True, out=print, serial=False):
    """--queue: where the pairs ran (the machine in each run's record) and how far apart a pair's arms started (each
    record's start time; serial: --queue-serial, the arms one after the other, no such line); with several machines
    also the ratio B/A per machine (over the pairs that ran there: per instance the shifted geomean over its seeds
    there) with its interval, and a warning when two machines' intervals do not overlap (the pooled ratio above then
    mixes machines that disagree); ratios=False (--det, counts): only the machines and their pairs. For the --out
    file."""
    def t(r):
        return min(r["time"], limit) if is_solved(r) else limit
    by = defaultdict(lambda: {"A": defaultdict(list), "B": defaultdict(list)})
    gaps = []
    for (side, n, s), ra in runs.items():
        rb = runs.get(("B", n, s))
        if side != "A" or void_pair(ra, rb) or n not in names or not ra.get("machine"):
            continue
        by[ra["machine"]]["A"][n].append(t(ra))
        by[ra["machine"]]["B"][n].append(t(rb))
        if ra.get("started") and rb.get("started") and not serial:
            gaps.append(abs(ra["started"] - rb.get("started")))
    if not by:
        return None
    rep = {"machines": {}}
    if serial:
        rep["serial"] = True
        out("  pairs one after the other (--queue-serial): arm A, then arm B in each unit")
    if gaps:
        gaps.sort()
        rep["pair_start_gap_s"] = {"max": gaps[-1], "median": gaps[len(gaps) // 2], "pairs": len(gaps)}
        out(f"  pairs side by side: the arms' start times differ by at most {gaps[-1]:.2f} s (median "
            f"{gaps[len(gaps) // 2]:.2f} s) over {len(gaps)} pairs")
    for mach in sorted(by):
        mn = sorted(by[mach]["A"])
        per = {n: (sgm(by[mach]["A"][n]), sgm(by[mach]["B"][n])) for n in mn}
        npairs = sum(len(v) for v in by[mach]["A"].values())
        rep["machines"][mach] = {"pairs": npairs, "instances": len(mn)}
        if len(by) > 1 and ratios:
            r, lo, hi = ratio_ci(per, mn, random.Random(0))
            rep["machines"][mach].update(ratio=r, ci90=[lo, hi])
    if len(by) == 1 or not ratios:
        out("  machines: " + ", ".join(f"{m} ({d['pairs']} pairs)" for m, d in rep["machines"].items()))
        return rep
    out("  per machine (each pair's arms on one machine; the ratio above pools them):")
    for mach, d in rep["machines"].items():
        out(f"    {mach:<12} {d['pairs']:4d} pairs on {d['instances']:3d} instances   ratio {d['ratio']:.3f}   "
            f"90% CI [{d['ci90'][0]:.3f}, {d['ci90'][1]:.3f}]")
    ms = list(rep["machines"].items())
    apart = [(a, b) for i, (a, da) in enumerate(ms) for b, db in ms[i + 1:]
             if da["ci90"][1] < db["ci90"][0] or db["ci90"][1] < da["ci90"][0]]
    rep["disagree"] = [list(p) for p in apart]
    for a, b in apart:
        out(f"  WARNING: the machines disagree: {a} [{rep['machines'][a]['ci90'][0]:.3f}, "
            f"{rep['machines'][a]['ci90'][1]:.3f}] and {b} [{rep['machines'][b]['ci90'][0]:.3f}, "
            f"{rep['machines'][b]['ci90'][1]:.3f}] do not overlap: read the pooled ratio with care")
    return rep


def job_crash(d):
    """A finished comparison's crashes ("crash" in its --out file; none in files written before T-0120)."""
    c = d.get("crash") or {}
    return {s: c.get(s, []) for s in ("A", "B")}


def job_in_band(d):
    """A finished comparison's in-band runs (T-0506; none in files written before it: those count as wrong there)."""
    c = d.get("in_band") or {}
    return {s: c.get(s, []) for s in ("A", "B")}


def job_invalid(d):
    """A finished comparison's invalid runs (T-0686; none in files written before it)."""
    c = d.get("invalid") or {}
    return {s: c.get(s, []) for s in ("A", "B")}


def job_gap_open(d):
    """A finished comparison's runs with the gap open (T-0686; none in files written before it)."""
    c = d.get("gap_open") or {}
    return {s: c.get(s, []) for s in ("A", "B")}


def job_point_off(d):
    """A finished comparison's NUMERIC runs with a point off (T-0710; none in files written before it)."""
    c = d.get("numeric_point_off") or {}
    return {s: c.get(s, []) for s in ("A", "B")}


# What run.py records of a run's settings (its meta): of one value in all runs of one comparison.
SETTINGS = ("time_limit", "work_limit", "threads", "mem_limit_mb", "gap", "judge")


def machine_kind(meta):
    """The kind of machine a run's meta names, without its versions: "Linux x86_64, 24 CPUs"; None when it is not on
    record. For a Mac that takes the processor's model too (its meta's "cpu", since T-0827): two Macs of other speeds
    can have the same number of CPUs."""
    system, arch, cpus = (meta.get("platform") or "").split("-")[0], meta.get("machine"), meta.get("cpu_count")
    if not (system and arch and cpus) or (system == "macOS" and not meta.get("cpu")):
        return None
    return f"{system} {arch}, {cpus} CPUs"


def settings_of(metas):
    """{setting: its distinct values} over the runs' metas, None among them for a run that does not record it; with the
    machines they ran on."""
    if not metas:
        return {}
    return {**{k: sorted({m.get(k) for m in metas}, key=str) for k in SETTINGS},
            "machine": sorted({machine_kind(m) for m in metas}, key=str),
            "processor": sorted({m.get("cpu") for m in metas}, key=str)}


def binary_id(solver):
    """Which program --a / --b is in a local comparison: its contents' hash (and the words after it), None when it
    cannot be read. The path says nothing: a build directory is built again. Found as run.py finds it: a Windows path's
    backslashes kept, <path>.exe and <dir>/Release/<name>.exe tried."""
    try:
        words = resolve_solver(solver)
        return " ".join([hashlib.sha256(Path(words[0]).read_bytes()).hexdigest()[:16]] + words[1:])
    except (OSError, IndexError):
        return None


def unit_metas(f):
    """The run.py metas in a queue job's saved units, for its --out file <queue home>/clients/<job>/<job>.json (where
    tools/abq.sh has it written); [] for a file elsewhere."""
    p = Path(f).resolve()
    if p.parent.name != p.stem or p.parent.parent.name != "clients":
        return []
    outs = sorted((p.parents[2] / "jobs" / p.stem).glob("u*/out/[AB]/*.json"))
    with ThreadPoolExecutor(max_workers=16) as ex:  # over a thousand small files, on a slow disk
        return [d["meta"] for d in ex.map(lambda o: json.loads(o.read_text()), outs) if d.get("results")]


def identity(f, d):
    """What the jobs of one comparison have in common, from a finished one's --out file f (its JSON d): {what: value},
    None for what is not on record. The runs' settings are in the file since T-0815; before, in the queue job's saved
    units."""
    setup, got = d.get("setup") or {}, {}
    for s in ("a", "b"):
        arm, commit, env = f"arm {s.upper()}'s", setup.get(f"{s}_commit"), setup.get(f"{s}_env")
        if commit is not None:  # --queue; a name such as HEAD (files before T-0815) may have moved between two jobs
            got[f"{arm} revision"] = f"{commit[:12]} {d[s]}" if re.fullmatch(r"[0-9a-f]{7,40}", commit) else None
        else:
            got[f"{arm} revision"] = setup.get(f"{s}_binary")
        args = d.get(f"{s}_args")
        got[f"{arm} arguments"] = None if args is None else " ".join(args.split()) or "none"
        # in any order, the last of one name counting, as run_side sets them
        got[f"{arm} environment"] = None if env is None else " ".join(
            f"{k}={v}" for k, v in sorted({k: v for k, _, v in (kv.partition("=") for kv in env.split())}.items())
        ) or "none"
    got["mode"] = "--det" if d.get("det") else "timed"
    got["warm starts"] = " ".join(map(str, setup.get("starts") or ())) or "none"
    settings = setup.get("settings") or settings_of(unit_metas(f))
    keys = SETTINGS
    if not d.get("det"):  # times compare on one kind of machine only; counts do not depend on it
        keys += ("machine",)
        if "machine" not in settings:  # a file from before it was in there (T-0827)
            settings = {**settings, **{k: v for k, v in settings_of(unit_metas(f)).items() if k not in settings}}
        if None not in (settings.get("processor") or [None]):  # where it is missed, machine is not on record
            keys += ("processor",)
    for k in keys:
        vals = settings.get(k) or [None]
        if k == "work_limit":
            vals = ["none" if v is None else v for v in vals]
        got[k] = None if None in vals else " and ".join(f"{v:.15g}" if isinstance(v, float) else str(v) for v in vals)
        if len(vals) > 1 and got[k] is not None:
            got[k] += " (mixed)"
    return got


def pool_refusal(jobs):
    """Why finished comparisons, [(name, --out file, its JSON)], are not one comparison on other seeds: a line for each
    mismatch, none when they are. What is not on record is a mismatch too: nothing shows that it is the same."""
    out, ids = [], [(name, identity(f, d)) for name, f, d in jobs]
    for name, got in ids:
        gone = [k for k, v in got.items() if v is None]
        if gone:
            out.append(f"{name}: not on record: {', '.join(gone)}")
        mixed = [f"{k} {v}" for k, v in got.items() if v is not None and v.endswith(" (mixed)")]
        if mixed:
            out.append(f"{name}: its own runs differ: {', '.join(mixed)}")
    first, one = ids[0]
    for name, got in ids[1:]:
        out += [f"{k}: {one[k]} in {first}, {got[k]} in {name}" for k in one
                if None not in (one[k], got.get(k)) and one[k] != got[k]]
    have = set(jobs[0][2]["per_instance"])
    for name, _, d in jobs[1:]:
        other = set(d["per_instance"])
        if other != have:
            only = [f"{len(x)} only in {w} ({', '.join(sorted(x)[:3])}{', ...' if len(x) > 3 else ''})"
                    for x, w in ((have - other, first), (other - have, name)) if x]
            out.append(f"models: {len(have)} in {first}, {len(other)} in {name}: {'; '.join(only)}")
    ran = {}
    for name, _, d in jobs:
        more = (d.get("det") or {}).get("more_seeds") or []
        if more:
            out.append(f"{name}: seeds {','.join(map(str, more))} ran on some of its models only (--more-seeds)")
        for s in d["seeds"] + more:
            ran.setdefault(s, []).append(name)
    for names in sorted({tuple(v) for v in ran.values() if len(v) > 1}):
        out.append(f"seeds: {','.join(str(s) for s in sorted(ran) if tuple(ran[s]) == names)} in "
                   f"{' and in '.join(names)}: a seed run again is no new evidence")
    return out


def pool_jobs(files, move=0.10):
    """--pool: one comparison over the seeds of several finished ones (their --out files: the same comparison on other
    seeds, e.g. a screen and its repeat on new seeds; anything else is refused with the mismatches, pool_refusal). An
    instance's time over all seeds is the shifted geomean of its per-job values weighted by their seed counts (exactly
    what one job over all the seeds would give); then the ratio and interval as above. Also lists the instances faster
    or slower by more than `move` in every job."""
    jobs = [(f, json.loads(Path(f).read_text())) for f in files]
    why = pool_refusal([(Path(f).stem, f, d) for f, d in jobs]) if len(jobs) > 1 else []
    if why:
        print("[ab] --pool: refused, not one comparison on other seeds:\n  " + "\n  ".join(why), file=sys.stderr)
        return 2
    names = sorted(jobs[0][1]["per_instance"])
    for f, d in jobs:
        inv, go = job_invalid(d), job_gap_open(d)
        po = job_point_off(d)
        print(f"{Path(f).stem}: seeds {','.join(map(str, d['seeds']))}  {len(d['per_instance'])} instances  "
              f"solved A {d['solved']['A']}  B {d['solved']['B']}  wrong A {len(d['wrong']['A'])}  "
              f"B {len(d['wrong']['B'])}, in band A {len(job_in_band(d)['A'])}  B {len(job_in_band(d)['B'])}  "
              f"CRASH A {len(job_crash(d)['A'])}  B {len(job_crash(d)['B'])}  ratio {d['ratio']:.3f}  90% CI [{d['ci90'][0]:.3f}, {d['ci90'][1]:.3f}]"
              + (f"  INVALID A {len(inv['A'])}  B {len(inv['B'])}" if inv["A"] or inv["B"] else "")
              + (f"  gap open A {len(go['A'])}  B {len(go['B'])}" if go["A"] or go["B"] else "")
              + (f"  numeric point off A {len(po['A'])}  B {len(po['B'])}" if po["A"] or po["B"] else ""))
    nseeds = sum(len(d["seeds"]) for _, d in jobs)
    per = {}
    for n in names:
        per[n] = tuple(math.exp(sum(len(d["seeds"]) * math.log(d["per_instance"][n][k] + 1) for _, d in jobs)
                                / nseeds) - 1 for k in (0, 1))
    ratio, lo, hi = ratio_ci(per, names, random.Random(0))
    solved = {s: sum(d["solved"][s] for _, d in jobs) for s in ("A", "B")}
    wrong = {s: [w for _, d in jobs for w in d["wrong"][s]] for s in ("A", "B")}
    crash = {s: [w for _, d in jobs for w in job_crash(d)[s]] for s in ("A", "B")}
    inband = {s: [w for _, d in jobs for w in job_in_band(d)[s]] for s in ("A", "B")}
    invalid = {s: [w for _, d in jobs for w in job_invalid(d)[s]] for s in ("A", "B")}
    gapopen = {s: sum(len(job_gap_open(d)[s]) for _, d in jobs) for s in ("A", "B")}
    pointoff = {s: sum(len(job_point_off(d)[s]) for _, d in jobs) for s in ("A", "B")}
    print(f"\npooled: instances {len(names)} x seeds {nseeds}")
    for s in ("A", "B"):
        print(f"  {s}: solved {solved[s]}/{len(names) * nseeds}  wrong {len(wrong[s])}, in band {len(inband[s])}  "
              f"CRASH {len(crash[s])}  INVALID {len(invalid[s])}  gap open {gapopen[s]}  "
              f"numeric point off {pointoff[s]}  "
              f"shifted geomean {sgm([per[n][0 if s == 'A' else 1] for n in names]):.3f}s")
    if lost_line(invalid, len(names) * nseeds):
        print(lost_line(invalid, len(names) * nseeds))
    verdict = "FASTER" if hi < 1.0 else "SLOWER" if lo > 1.0 else "no significant difference"
    print(f"  ratio B/A of shifted geomeans: {ratio:.3f}   90% CI [{lo:.3f}, {hi:.3f}]  -> B is {verdict}"
          + not_a_pass(wrong, crash, invalid))

    def r(d, n):
        a, b = d["per_instance"][n]
        return (b + 1) / (a + 1)
    for title, test in ((f"faster by more than {move:.0%} in every job", lambda x: x < 1 - move),
                        (f"slower by more than {move:.0%} in every job", lambda x: x > 1 + move)):
        same = sorted((n for n in names if all(test(r(d, n)) for _, d in jobs)), key=lambda n: (per[n][1] + 1) /
                      (per[n][0] + 1), reverse=title.startswith("slower"))
        print(f"\n{title}: {len(same)}")
        for n in same:
            print(f"  {n:34s} " + "   ".join(f"A {d['per_instance'][n][0]:7.2f}s B {d['per_instance'][n][1]:7.2f}s"
                                             for _, d in jobs))
    report_failures(wrong, crash, inband, invalid)
    return 1 if not_a_pass(wrong, crash, invalid) else 0


def not_a_pass(wrong, crash, invalid):
    """The verdict line's tail ("" for a pass): a wrong answer, a crash (T-0120) or an invalid run (T-0686) in either
    arm makes the comparison no pass, and the exit code 1."""
    nc, ni = (len(x["A"]) + len(x["B"]) for x in (crash, invalid))
    why = [f"{len(wrong[s])} wrong in {s}" for s in ("A", "B") if wrong[s]]
    if nc:
        why.append(f"{nc} CRASH(ES) (A {len(crash['A'])}, B {len(crash['B'])})")
    if ni:
        why.append(f"{ni} INVALID (A {len(invalid['A'])}, B {len(invalid['B'])})")
    return "   !!! NOT A PASS: " + ", ".join(why) if why else ""


def void_line(void):
    """The summary's line on the pairs (instance, seed) that void_pair leaves out of the ratio."""
    return (f"  {len(void)} pair{'s' * (len(void) != 1)} without a verdict on speed (an arm wrong or invalid), counted "
            "at a ratio of 1: " + ", ".join(f"{n} seed {s}" for n, s in sorted(void)[:20])
            + (", ..." if len(void) > 20 else ""))


NO_RESULT = "queue unit failed"  # the start of the message of a run whose queue unit left no record


def lost_line(invalid, npairs):
    """The summary's line on the pairs dropped because a queue unit left no result in an arm (T-0980): how many, and
    which; "" for none. invalid: {side: [(instance, seed, message)]}. They are among void_line's pairs."""
    lost = sorted({(n, s) for side in ("A", "B") for n, s, msg in invalid[side] if msg.startswith(NO_RESULT)})
    return (f"  {len(lost)} of {npairs} pairs dropped, a queue unit without a result: "
            + ", ".join(f"{n} seed {s}" for n, s in lost[:20]) + (", ..." if len(lost) > 20 else "")) if lost else ""


def report_failures(wrong, crash, inband, invalid):
    """The closing lines: each in-band run (no failure, lib/verdict.py), each wrong answer, each run that died and each
    invalid one, by arm, instance and seed."""
    for side in ("A", "B"):
        for name, seed, msg in inband[side]:
            print(f"in band {side} {name} seed {seed}: {msg.removeprefix('in band: ')}")
    for side in ("A", "B"):
        for name, seed, msg in wrong[side]:
            print(f"!!! WRONG {side} {name} seed {seed}: {msg}")
    for side in ("A", "B"):
        for name, seed, msg in crash[side]:
            print(f"!!! CRASH {side} {name} seed {seed}: {msg}")
    for side in ("A", "B"):
        for name, seed, msg in invalid[side]:
            print(f"!!! INVALID {side} {name} seed {seed}: {msg}")


def is_solved(r):
    """Solved: agreeing with the reference, or optimal and verified where there is none."""
    return r["class"] == "ok" or (r["class"] == "noref" and r.get("status") == "optimal")


# Equal in both arms: the switch did not act ("work": the summary's work count, None in both for binaries before it).
DET_KEYS = ("status", "nodes", "lp_iterations", "work", "objective")


def at_work_limit(r, limit):
    """--det: the run stopped at its work limit (--work-limit: popso's ITERATION_LIMIT; nothing wrong found) within
    the time limit `limit`. One that stopped there only after the time limit stopped where the clock let it (the work
    limit is tested at the root's end and between rounds of the tree: a root that ran out of time ends at the clock,
    t0036-cutrows9: dano3_5 seed 2 at 186.6 s and 3.5e11 work for W = 1.5e11)."""
    return r.get("status") == "iterlimit" and r.get("class") == "unsolved" and r["time"] < limit


def on_clock(r, limit):
    """--det: the run ended on its -t clock (time limit; or its work limit reached only after the clock), neither
    solved nor at its work limit nor at the memory limit. Where it ended depends on the machine's speed and what ran
    beside it, not on the work count alone (T-0339: a node with more declared threads than cores in use)."""
    return (not is_solved(r) and not memory_stop(r) and not at_work_limit(r, limit)
            and r.get("status") in ("timelimit", "iterlimit"))


def memory_stop(r):
    """--det: the run stopped at the memory limit (T-0063). In deterministic mode popso decides that stop on its
    counted heap at deterministic points, the same on machines of one system in most runs, but about 2 MB of the
    count still depends on the run, so a stop near the threshold can differ between runs; at the resident size
    (popso's safety net, run.py's mem_net, the log's "Memory limit by resident size", or run.py's kill above the RSS
    cap) it depends on the machine."""
    return bool(r.get("mem_net")) or r.get("status") == "memlimit"


def det_class(ra, rb, limit):
    """--det: the class of one instance and seed. "void": an arm wrong or invalid (void_pair; counted as the limit in
    both arms, a ratio of 1, and not as changed). "untouched": both arms solved it, or both stopped at the work limit
    (--work-limit, at_work_limit), with the same status, nodes, LP iterations, work and objective (at the work limit
    also the same final bound), and the same presolved size and root bound where both printed them (in
    deterministic mode: the same search, the switch did not act; on MIPLIB a presolve switch once left all four
    counts equal on a model it had changed: physiciansched6-2, solved without a counted LP iteration); "unsolved":
    neither arm solved it and not both stopped at the work limit (both count as the time limit, a ratio of exactly 1
    either way; counts that stop with the clock cannot show whether the switch acted); "changed": everything else,
    also both arms at the work limit in the tree with other counts (as with solved ones: the switch acted; the times
    count as the limit, a ratio of 1, the counts as what each arm did by then). Both at the work limit with other
    counts where an arm stopped at the root's end (nodes <= 1, the root having passed W) are unsolved: the root runs
    without a work test, and its clock caps (the cut loop's share of the time) can shape a long one (A/A on
    miplib_decidable, t0036-aa-scr: neos-3216931-puriri ended its root at 61-64 s with other LP iterations)."""
    if void_pair(ra, rb):
        return "void"
    if memory_stop(ra) or memory_stop(rb):
        return "memory"
    sa, sb = is_solved(ra), is_solved(rb)
    both_limit = at_work_limit(ra, limit) and at_work_limit(rb, limit)
    if (((sa and sb) or both_limit) and all(ra.get(k) is not None for k in ("nodes", "lp_iterations"))
            and all(ra.get(k) == rb.get(k) for k in DET_KEYS)  # objective None in both: infeasible, unbounded
            and (not both_limit or ra.get("bound") == rb.get("bound"))
            and det_where(ra, rb) == "tree"):
        return "untouched"
    in_tree = both_limit and min(ra.get("nodes") or 0, rb.get("nodes") or 0) > 1
    if not sa and not sb and not in_tree:
        return "unsolved"
    return "changed"


def seed_list(seeds):
    return ("seeds " if len(seeds) > 1 else "seed ") + ",".join(map(str, seeds))


def det_where(ra, rb):
    """--det: where the arms part, as far as the log shows: "presolve" (other presolved size), "root" (other root
    bound), else "tree" (also when a run printed neither)."""
    for key, where in (("presolved", "presolve"), ("root_bound", "root")):
        if ra.get(key) is not None and rb.get(key) is not None and ra[key] != rb[key]:
            return where
    return "tree"


def det_times(ra, rb, limit, count=None):
    """--det: the pair's times (A, B) as the comparison counts them. Capped at the limit, unsolved = the limit; an
    untouched pair gets the mean of its two times on both sides (in the shifted geomean's terms: a ratio of exactly
    1, the instance keeps its weight). With `count` (a record key: lp_iterations, nodes, work) the pair's times are
    count-based instead: at the pair's time scale T (the geometric mean of its two times) A gets T / sqrt(q) and B
    T * sqrt(q), q = (count B + 1) / (count A + 1), so the pair's ratio is the count ratio damped by the 1 s shift
    as the times are (a count stops with the clock: an arm at the limit counts what it did by then)."""
    ta, tb = (min(r["time"], limit) if is_solved(r) else limit for r in (ra, rb))
    cls = det_class(ra, rb, limit)
    if cls in ("unsolved", "memory", "void"):
        return limit, limit
    if cls == "untouched":
        m = math.exp((math.log(ta + 1) + math.log(tb + 1)) / 2) - 1
        return m, m
    if count is None or ra.get(count) is None or rb.get(count) is None:
        return ta, tb
    scale = math.sqrt(max(ta, 1e-3) * max(tb, 1e-3))
    q = math.sqrt((rb[count] + 1) / (ra[count] + 1))
    return scale / q, scale * q


def det_per(runs, names, limit, count=None):
    """--det: per instance the shifted geomeans over its seeds of det_times (A, B)."""
    seeds = defaultdict(list)
    for (side, n, s) in runs:
        if side == "A" and ("B", n, s) in runs:
            seeds[n].append(s)
    per = {}
    for n in names:
        ts = [det_times(runs[("A", n, s)], runs[("B", n, s)], limit, count) for s in sorted(seeds[n])]
        ts = ts or [(limit, limit)]  # no seed with a record in both arms
        per[n] = (sgm([t[0] for t in ts]), sgm([t[1] for t in ts]))
    return per


def det_report(runs, names, first, more, sampled, args, out=print):
    """--det: the summary of the pairs (runs[(side, name, seed)] = run.py record; `first` the seeds all instances
    ran, `more` the further seeds, run on the instances changed under `first` and on `sampled`, a sample of the
    untouched ones). Returns the block for --out."""
    limit = args.time_limit
    pairs = sorted((n, s) for (side, n, s) in runs if side == "A" and ("B", n, s) in runs and n in names)
    cls = {p: det_class(runs[("A",) + p], runs[("B",) + p], limit) for p in pairs}
    where = {p: det_where(runs[("A",) + p], runs[("B",) + p]) for p in pairs}
    count = defaultdict(int)
    for c in cls.values():
        count[c] += 1
    res = {"classes": dict(count), "first_seeds": first, "more_seeds": more, "sampled": sampled}
    # Pairs that stopped at the work limit (--work-limit) in both arms: unsolved by both under a time limit.
    both_w = {p for p in pairs if at_work_limit(runs[("A",) + p], limit) and at_work_limit(runs[("B",) + p], limit)}
    at_limit, chg_limit, uns_limit = (sum(cls[p] == c for p in both_w) for c in ("untouched", "changed", "unsolved"))
    res["untouched_at_work_limit"] = at_limit
    res["changed_at_work_limit"] = chg_limit
    res["unsolved_at_work_limit"] = uns_limit
    out(f"\ndeterministic pairs (instance x seed): {len(pairs)}: untouched {count['untouched']} (same status, nodes, "
        f"LP iterations, work, objective, presolved size, root bound"
        + (f"; {at_limit} of them at the work limit in both arms" if at_limit else "")
        + f"), changed {count['changed']}"
        + (f" ({chg_limit} of them at the work limit in both arms)" if chg_limit else "")
        + f", unsolved by both {count['unsolved']}"
        + (f" ({uns_limit} of them at the work limit in both arms with other counts, an arm stopped at the root's end)"
           if uns_limit else ""))
    clock = [(p, "".join(side for side in ("A", "B") if on_clock(runs[(side,) + p], limit))) for p in pairs]
    clock = [(p, arms) for p, arms in clock if arms]
    res["clock_runs"] = [[n, s, arms] for (n, s), arms in clock]
    if clock:
        wl = getattr(args, "work_limit", None)
        out(f"  runs that ended on the -t clock ({limit:g} s)" + (" before their work limit" if wl is not None else "")
            + f" (where they stop depends on the machine and what ran beside it): {sum(len(a) for _, a in clock)} of "
            f"{2 * len(pairs)} runs in {len(clock)} pairs: "
            + ", ".join(f"{n} (seed {s}{'' if arms == 'AB' else ', ' + arms + ' only'})" for (n, s), arms in clock))
    memory = sorted(f"{n} (seed {s})" for (n, s), c in cls.items() if c == "memory")
    res["memory_instances"] = memory
    if memory:
        out(f"  memory cases (an arm stopped at the memory limit, a stop that can differ between runs or machines; "
            f"counted as unsolved by both, not as changed): {len(memory)}: " + ", ".join(memory))
    void = sorted(f"{n} (seed {s})" for (n, s), c in cls.items() if c == "void")
    res["void_instances"] = void
    if void:
        out(f"  void pairs (an arm wrong or invalid, listed at the end; counted at 1, not as changed): {len(void)}: "
            + ", ".join(void))
    acts = defaultdict(int)
    for p in pairs:
        if cls[p] != "untouched":
            acts[(cls[p], where[p])] += 1
    out("  where the arms part (first difference in the log): changed: " +
        ", ".join(f"{w} {acts[('changed', w)]}" for w in ("presolve", "root", "tree")) +
        "; unsolved by both: presolve " + f"{acts[('unsolved', 'presolve')]}, root {acts[('unsolved', 'root')]}, "
        f"no difference before the tree {acts[('unsolved', 'tree')]}")

    # The work count (popso's "Work:" line) where the runs printed it (binaries before it did not).
    has_work = any(runs[(side,) + p].get("work") is not None for p in pairs for side in ("A", "B"))
    measures = (("time", None),) + ((("work", "work"),) if has_work else ()) + (
        ("LP iterations", "lp_iterations"), ("nodes", "nodes"))
    # per[measure][name] = (A, B): shifted geomeans over the instance's seeds
    per = {label: det_per(runs, names, limit, key) for label, key in measures}
    changed = sorted({n for (n, s), c in cls.items() if c == "changed"})
    res["changed_instances"] = changed
    for title, group, key in (("changed", changed, "changed"), ("all, untouched and unsolved-by-both pairs at "
                                                                 "exactly 1", names, "overall")):
        out(f"\nratio B/A over {len(group)} instances ({title}), 90% CI:" + ("" if group else " none"))
        res[key] = {"instances": len(group)}
        if not group:
            continue
        for label, _ in measures:
            r, lo, hi = ratio_ci(per[label], group, random.Random(0))
            res[key][label] = {"ratio": r, "ci90": [lo, hi]}
            unit = "s" if label == "time" else ""
            ga = sgm([per[label][n][0] for n in group])
            gb = sgm([per[label][n][1] for n in group])
            out(f"  {label + ':':15s} {r:.3f}   [{lo:.3f}, {hi:.3f}]" +
                (f"   A {ga:.3f}{unit}  B {gb:.3f}{unit}" if label == "time" else ""))
    out("  (count-based: each changed pair's count ratio at its time scale, shift 1 s as for the times; an arm at "
        "the limit counts what it did by then)")

    if changed:
        def rat(label, n):
            a, b = per[label][n]
            return (b + 1) / (a + 1)
        # Where the LP iterations do not tell the time: on opposite sides of 1 by more than 10%, or a factor 1.5
        # apart (on MIPLIB: instances solved at the root whose LP iteration counts swing by 5-30x while the time
        # stays, the work being presolve, heuristics and separation). Not where every changed pair is at the work
        # limit in both arms (their times count as the limit: they tell nothing there).
        at_w = {n: sum(p in both_w and cls[p] == "changed" for p in pairs if p[0] == n) for n in changed}
        timed = [n for n in changed if at_w[n] < sum(cls[p] == "changed" for p in pairs if p[0] == n)]

        def disagreeing(label):
            lt, lc = ({n: math.log(rat(m, n)) for n in timed} for m in ("time", label))
            return [n for n in timed if (lt[n] * lc[n] < 0 and min(abs(lt[n]), abs(lc[n])) > math.log(1.1))
                    or abs(lt[n] - lc[n]) > math.log(1.5)]
        disagree = disagreeing("LP iterations")
        res["disagree"] = disagree
        wdis = disagreeing("work") if has_work else []
        if has_work:
            res["disagree_work"] = wdis
        out(f"\nchanged instances ({len(changed)}; ratios B/A of time, " + ("work, " if has_work else "") +
            f"LP iterations, nodes; pairs changed / run; where): time and LP iterations on opposite sides of 1 by more "
            f"than 10% or a factor 1.5 apart (<>) on {len(disagree)}"
            + (f"; time and work so (w) on {len(wdis)}" if has_work else "")
            + (f" (of {len(timed)}; k at W: k changed pairs at the work limit in both arms, the times there count as "
               f"the limit)" if len(timed) < len(changed) else ""))
        for n in sorted(changed, key=lambda n: rat("time", n)):
            ps = [(m, s) for (m, s) in pairs if m == n]
            nch = sum(cls[p] == "changed" for p in ps)
            ws = sorted({where[p] for p in ps if cls[p] == "changed"})
            sa = sum(is_solved(runs[("A",) + p]) for p in ps)
            sb = sum(is_solved(runs[("B",) + p]) for p in ps)
            out(f"  {n:34s} A {per['time'][n][0]:7.2f}s B {per['time'][n][1]:7.2f}s  {rat('time', n):6.3f} "
                + (f"{rat('work', n):6.3f} " if has_work else "") +
                f"{rat('LP iterations', n):6.3f} {rat('nodes', n):6.3f}  {nch}/{len(ps)}  {','.join(ws):13s}"
                + (f"  solved A {sa} B {sb}" if sa != sb else "") + (f"  {at_w[n]} at W" if at_w[n] else "")
                + ("  <>" if n in disagree else "") + ("  w" if n in wdis else ""))
    one = [(p, is_solved(runs[("A",) + p])) for p in pairs
           if cls[p] != "void" and is_solved(runs[("A",) + p]) != is_solved(runs[("B",) + p])]
    res["one_arm"] = [[n, s, "A" if a else "B"] for (n, s), a in one]
    out(f"\nsolved by one arm only: {len(one)} (A only {sum(a for _, a in one)}, B only {sum(not a for _, a in one)})")
    for (n, s), a in one:
        ra, rb = runs[("A", n, s)], runs[("B", n, s)]
        out(f"  {n:34s} seed {s}  A {ra['status']} {ra['time']:.2f}s  B {rb['status']} {rb['time']:.2f}s")
    if more:
        # The assumption behind --more-seeds: an instance untouched under the first seeds stays untouched.
        failed = sorted({n for (n, s) in pairs if n in sampled and s in more and cls[(n, s)] == "changed"})
        res["sample_changed"] = failed
        out(f"\nuntouched under {seed_list(first)}, sampled {len(sampled)} and run with {seed_list(more)}: changed "
            f"under a further seed on {len(failed)}" + (f" ({', '.join(failed)})" if failed else ""))
    res["pairs"] = {f"{n}/{s}": {"class": cls[(n, s)], "where": where[(n, s)],
                                 **{side: {k: runs[(side, n, s)].get(k) for k in ("status", "time", "nodes",
                                                                                   "lp_iterations", "work",
                                                                                   "objective", "bound")}
                                    for side in ("A", "B")}} for (n, s) in pairs}
    return res


def rel_gap(z, bound):
    """Relative gap of objective z to dual bound `bound`: |z - bound| / max(1e-9, |z|), capped at 1; 1 without a
    solution or without a bound."""
    if z is None or bound is None:
        return 1.0
    return min(1.0, abs(z - bound) / max(1e-9, abs(z)))


def bound_gap(bound, ref):
    """Distance of a dual bound to the reference objective: |bound - ref| / max(1e-9, |ref|), capped at 1; 1
    without a bound; None without a reference. The absolute value makes it the same for both senses."""
    if ref is None:
        return None
    if bound is None:
        return 1.0
    return min(1.0, abs(bound - ref) / max(1e-9, abs(ref)))


def bounds_block(title, names, runs, top=10, out=print):
    """--bounds: what the sides reached at the time limit on `names` (runs[side][name]: list over seeds of dicts
    with objective, bound, ref). Per instance the mean over seeds of the relative gap and of the bound gap;
    counts of B better / worse / equal (within 1% of the larger gap), the geometric mean of
    (bound gap B + 1e-4) / (bound gap A + 1e-4), and the largest moves. Returns the block as a dict."""
    def mean(xs):
        return sum(xs) / len(xs)

    per = {}
    for n in names:
        e = {}
        for side in ("A", "B"):
            rs = runs[side][n]
            e["gap_" + side] = mean([rel_gap(r["objective"], r["bound"]) for r in rs])
            bg = [bound_gap(r["bound"], r["ref"]) for r in rs]
            e["bound_gap_" + side] = mean(bg) if all(g is not None for g in bg) else None
        per[n] = e

    def compare(key, ns):
        better = worse = equal = 0
        for n in ns:
            a, b = per[n][key + "_A"], per[n][key + "_B"]
            if abs(b - a) <= 0.01 * max(a, b) + 1e-12:
                equal += 1
            elif b < a:
                better += 1
            else:
                worse += 1
        return better, worse, equal

    res = {"instances": len(names), "per_instance": per}
    out(f"\n{title}: {len(names)} instances")
    if not names:
        return res
    g_ma, g_mb = mean([per[n]["gap_A"] for n in names]), mean([per[n]["gap_B"] for n in names])
    gb, gw, ge = compare("gap", names)
    res["gap"] = {"A": g_ma, "B": g_mb, "b_better": gb, "b_worse": gw, "equal": ge}
    out(f"  gap        mean A {g_ma:.5f}  B {g_mb:.5f}   B better {gb}, worse {gw}, equal {ge}")
    rnames = [n for n in names if per[n]["bound_gap_A"] is not None]
    if rnames:
        b_ma, b_mb = mean([per[n]["bound_gap_A"] for n in rnames]), mean([per[n]["bound_gap_B"] for n in rnames])
        bb, bw, be = compare("bound_gap", rnames)
        geo = math.exp(mean([math.log((per[n]["bound_gap_B"] + 1e-4) / (per[n]["bound_gap_A"] + 1e-4))
                             for n in rnames]))
        res["bound_gap"] = {"instances": len(rnames), "A": b_ma, "B": b_mb, "b_better": bb, "b_worse": bw,
                            "equal": be, "geomean_ratio": geo}
        out(f"  bound gap  mean A {b_ma:.5f}  B {b_mb:.5f}   B better {bb}, worse {bw}, equal {be}   "
            f"(over {len(rnames)} with a reference)")
        out(f"  geometric mean of (bound gap B + 1e-4) / (bound gap A + 1e-4): {geo:.4f}")

    # Largest moves: on the bound gap where there is a reference, else on the gap.
    def move(n):
        k = "bound_gap" if per[n]["bound_gap_A"] is not None else "gap"
        return k, math.log((per[n][k + "_B"] + 1e-4) / (per[n][k + "_A"] + 1e-4))

    def show(n):
        e = per[n]
        bg = (f"  bound gap A {e['bound_gap_A']:.5f}  B {e['bound_gap_B']:.5f}" if e["bound_gap_A"] is not None
              else "  (no reference)")
        return f"    {n:34s} gap A {e['gap_A']:.5f}  B {e['gap_B']:.5f}{bg}"

    moved = sorted(names, key=lambda n: move(n)[1])
    for head, ns in (("largest improvements (B smaller):", [n for n in moved if move(n)[1] < -0.01]),
                     ("largest losses (B larger):", [n for n in moved[::-1] if move(n)[1] > 0.01])):
        out("  " + head + ("" if ns else " none"))
        for n in ns[:top]:
            out(show(n))
    return res


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--pool":
        pp = argparse.ArgumentParser(prog="ab.py --pool", description=pool_jobs.__doc__)
        pp.add_argument("files", nargs="+", metavar="JSON", help="--out files of finished comparisons")
        pp.add_argument("--move", type=float, default=0.10, help="threshold of the instance list (default 0.10)")
        pa = pp.parse_args(sys.argv[2:])
        sys.exit(pool_jobs(pa.files, pa.move))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="solver binary A (baseline)")
    ap.add_argument("--b", required=True, help="solver binary B (candidate)")
    ap.add_argument("--a-args", default="")
    ap.add_argument("--b-args", default="")
    ap.add_argument("--a-env", default="", help="environment for A, e.g. 'MILP_NO_RCFIX=1'")
    ap.add_argument("--b-env", default="")
    ap.add_argument("--a-cache", metavar="DIR", help="keep and reuse the A results per seed (screening; see above)")
    ap.add_argument("--a-key", help="with --a-cache: identifies A instead of the binary's contents (e.g. a commit "
                                    "whose default behaviour the tested commit still has)")
    ap.add_argument("--seeds", help="comma list (default 1,2,3; with --det 1)")
    ap.add_argument("--det", action="store_true",
                    help="both arms in deterministic mode (--deterministic): runs with the same counts in both arms "
                         "are untouched by the switch (ratio exactly 1), the summary is over the changed ones (see "
                         "above)")
    ap.add_argument("--more-seeds", type=int, default=0, metavar="N",
                    help="with --det: N further seeds (after the last of --seeds) on the instances changed under "
                         "--seeds only")
    ap.add_argument("--check-untouched", type=int, default=0, metavar="K",
                    help="with --more-seeds: the further seeds also on K instances untouched under --seeds (a "
                         "random sample): how often an untouched instance turns changed under another seed")
    ap.add_argument("-t", "--time-limit", type=float, default=60)
    ap.add_argument("--work-limit", type=float, metavar="W",
                    help="with --det: both arms stop at work count W (run.py --work-limit; the time limit stays as a "
                         "safety net): pairs at the work limit with equal counts are untouched (see above)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("-j", "--jobs", type=int, default=1,
                    help="parallel solver runs: run.py -j, and the size of the pool all runs share (see above)")
    ap.add_argument("--mem-limit", type=int, default=1500)
    ap.add_argument("--gap", type=float, default=1e-6)
    ap.add_argument("--sizes")
    ap.add_argument("--families")
    ap.add_argument("--max-size")
    ap.add_argument("--miplib", action="store_true")
    ap.add_argument("--set", action="append", default=[], help="instance list (see run.py --set)")
    ap.add_argument("--out", help="write the comparison as JSON here")
    ap.add_argument("--keep-logs", action="store_true", help="keep the solver logs (run.py --keep-sols)")
    ap.add_argument("--sequential", action="store_true", help="with -j > 1: one run.py at a time (no shared pool)")
    ap.add_argument("--primal", action="store_true",
                    help="popso only: also compare the primal integral (run.py --trace): mean primal gap over the "
                         "time limit per side, B - A with a 90%% bootstrap interval")
    ap.add_argument("--bounds", action="store_true",
                    help="also compare what the sides reached at the time limit: on the instances unsolved in every "
                         "run of both sides (and on those one side solves and the other never), the final gap and "
                         "the dual bound's distance to the reference objective, per side")
    ap.add_argument("--starts", metavar="DIR", help="warm starts for both sides (run.py --starts)")
    ap.add_argument("--b-starts", metavar="DIR",
                    help="warm starts for side B only: with the optima as starts, B/A is what knowing the final "
                         "solution from the beginning is worth")
    q = ap.add_argument_group("job queue", "--queue runs every seed and instance as one unit of the job queue "
                              "(tools/jobq.py, a development tool that not every checkout has): both arms side by "
                              "side on one of the queue's machines (the record of each run names it, with its start "
                              "time), each with its commit's build (--a and --b are build/popso or build-t/popso, the "
                              "commits --a-commit and --b-commit), with this checkout's committed run.py; -j and "
                              "--sequential do not apply. In default mode the job's class is timed (the "
                              "timed-capable machines only; a pair reserves 2 x --mem-limit in a machine's slot pool, "
                              "as two runs of a pool job do); with --det count. A pair of an untimed class (count, "
                              "check) declares the memory its instance took in the queue's recorded runs on the "
                              "machines' platform (1.5x, at least 1 GB per arm) when that is below the full "
                              "2 x (1.25 x --mem-limit + 384 MB); a pair the runner stops over the lower figure runs "
                              "again in full, as the job <name>-m<idx>, and only that run counts (tools/jobq.py "
                              "peaks). Over several machines the summary also gives the ratio per machine, and a "
                              "warning when their intervals do not overlap")
    q.add_argument("--queue", action="store_true", help="run the comparison through the job queue")
    q.add_argument("--a-commit", default="HEAD", help="--queue: the commit of arm A (default HEAD)")
    q.add_argument("--b-commit", default="HEAD", help="--queue: the commit of arm B (default HEAD)")
    q.add_argument("--queue-prio", default="normal", choices=["now", "normal", "background"])
    q.add_argument("--queue-class", choices=["count", "check", "timed", "timed-abs"],
                   help="timed (default; times compared: timed-capable machines only), timed-abs (every pair alone "
                        "on --queue-machine), count (deterministic: with --det, the default there; any machine) or "
                        "check (with --det)")
    q.add_argument("--queue-machine", help="--queue-class timed-abs: the machine")
    q.add_argument("--queue-tags", default="", help="comma list of machine tags the units need")
    q.add_argument("--queue-name", help="the job's name")
    q.add_argument("--queue-attach", action="store_true",
                   help="collect the job named --queue-name if it is in the queue already (the same units) instead "
                        "of submitting it (a client started again: tools/jobq.py client)")
    q.add_argument("--queue-full-mem", action="store_true",
                   help="every pair declares its full memory, 2 x (1.25 x --mem-limit + 384 MB), whatever the "
                        "recorded peaks say")
    q.add_argument("--queue-serial", action="store_true",
                   help="with --det (class count or check): a pair's arms one after the other in its unit (A, then "
                        "B), not side by side: the unit takes --threads threads and one arm's memory (the larger "
                        "arm's recorded peak), for twice the time. Counts do not need the arms together, and a unit "
                        "half a node's size runs beside others where a whole-node one waits for a node to drain "
                        "(T-0224)")
    q.add_argument("--queue-dry-run", action="store_true",
                   help="print the pairs the job would have (memory declared, full and held) and the first one's "
                        "command, and stop: nothing is submitted")
    ap.add_argument("instances", nargs="*")
    args = ap.parse_args()
    if args.queue:
        args.queue_class = args.queue_class or ("count" if args.det else "timed")
        if not args.det and args.queue_class in ("count", "check"):
            ap.error(f"--queue-class {args.queue_class} needs --det: a comparison of times runs as timed or "
                     "timed-abs (on the timed-capable machines)")
        if (args.queue_class == "timed-abs") != bool(args.queue_machine):
            ap.error("--queue-class timed-abs goes with --queue-machine (and only it)")
        if args.queue_attach and not args.queue_name:
            ap.error("--queue-attach needs --queue-name")
        for opt, val in (("--a-cache", args.a_cache), ("--keep-logs", args.keep_logs), ("--starts", args.starts),
                         ("--b-starts", args.b_starts)):
            if val:
                ap.error(f"{opt} does not go with --queue")
    if args.queue_serial and not (args.queue and args.queue_class in ("count", "check")):
        ap.error("--queue-serial goes with --queue and --det (class count or check): times are compared side by "
                 "side")
    seeds = [int(s) for s in (args.seeds or ("1" if args.det else "1,2,3")).split(",")]
    if (args.more_seeds or args.check_untouched or args.work_limit is not None) and not args.det:
        ap.error("--more-seeds, --check-untouched and --work-limit need --det")
    if args.det:
        for opt in ("a_args", "b_args"):
            if "--deterministic" not in getattr(args, opt).split():
                setattr(args, opt, (getattr(args, opt) + " --deterministic").strip())
    t_start = time.time()

    # times[side][instance] -> list over seeds
    times = {"A": defaultdict(list), "B": defaultdict(list)}
    solved = {"A": 0, "B": 0}
    wrong = {"A": [], "B": []}
    crash = {"A": [], "B": []}  # (instance, seed, message) of the runs that died (crash_msg)
    inband = {"A": [], "B": []}  # the same of the runs in band (lib/verdict.py): not wrong, but named
    invalid = {"A": [], "B": []}  # the same of the runs that left nothing to judge (invalid_msg), or no record
    gapopen = {"A": [], "B": []}  # (instance, seed, gap) of the right answers whose own bound leaves the gap open
    pointoff = {"A": [], "B": []}  # (instance, seed, miss) of the NUMERIC runs whose point misses the model
    pint ={"A": defaultdict(list), "B": defaultdict(list)}  # primal integrals per instance (--primal)
    fgap = {"A": defaultdict(list), "B": defaultdict(list)}  # final primal gaps per instance (--primal)
    bruns = {"A": defaultdict(list), "B": defaultdict(list)}  # final objective and bound per run (--bounds)
    runs = {}  # (side, instance, seed) -> run.py record (--det)
    plan = make_plan(seeds, args)
    ids = {} if args.queue else {"a_binary": binary_id(args.a), "b_binary": binary_id(args.b)}  # before they run
    results = run_plan(plan, args)
    more, sampled, t_first = [], [], time.time()
    if args.more_seeds:
        # The further seeds only where the first ones changed something (an untouched instance is assumed to stay
        # untouched: --check-untouched tests that on a sample).
        first = {(side, r["instance"], seed): r for (seed, (side, *_)), res in zip(plan, results)
                 for r in res["results"]}
        files = {r["instance"]: r["file"] for r in first.values()}
        cls = defaultdict(set)
        for (side, n, s), r in first.items():
            if side == "A" and ("B", n, s) in first:
                cls[n].add(det_class(r, first[("B", n, s)], args.time_limit))
        changed = sorted(n for n in cls if "changed" in cls[n])
        untouched = sorted(n for n in cls if cls[n] == {"untouched"})
        nvoid = sum("void" in c and "changed" not in c for c in cls.values())
        sampled = sorted(random.Random(1).sample(untouched, min(args.check_untouched, len(untouched))))
        more = [max(seeds) + i for i in range(1, args.more_seeds + 1)]
        print(f"[ab] {seed_list(seeds)}: {len(changed)} instances changed, {len(untouched)} untouched, "
              f"{len(cls) - len(changed) - len(untouched) - nvoid} unsolved by both"
              + (f", {nvoid} with a wrong or invalid run" if nvoid else "") + f" ({(t_first - t_start) / 60:.1f} min); "
              f"{seed_list(more)} on {len(changed)} changed"
              + (f" and {len(sampled)} untouched (sample)" if sampled else ""), flush=True)
        if changed or sampled:
            args2 = argparse.Namespace(**vars(args))
            args2.instances = [str(BENCH.parent / files[n]) for n in changed + sampled]
            args2.set, args2.sizes, args2.families, args2.max_size, args2.miplib = [], None, None, None, False
            plan2 = make_plan(more, args2, len(seeds))
            results += run_plan(plan2, args2)
            plan += plan2
    left = defaultdict(int)  # instance -> pairs left out by tools/many_cut.py (T-0340), counted at 1 below
    for (seed, (side, *_)), res in zip(plan, results):
        for r in res["results"]:
            if r["class"] == "skipped":
                left[r["instance"]] += side == "A"
            else:
                runs[(side, r["instance"], seed)] = r
    void = {(n, s) for _, n, s in runs if void_pair(runs.get(("A", n, s)), runs.get(("B", n, s)))}
    for n, s in sorted(void):
        for side in ("A", "B"):
            if (side, n, s) not in runs:
                invalid[side].append((n, s, "no record"))
    for (seed, (side, *_)), res in zip(plan, results):
        for r in res["results"]:
            name = r["instance"]
            if r["class"] == "skipped":
                continue
            # Solved: agreeing with the reference, or optimal and verified where there is none (QPLIB / CBLIB
            # instances without references counted as unsolved before: every time the limit, every ratio 1).
            ok = is_solved(r)
            if r["class"] == "WRONG":
                wrong[side].append((name, seed, r.get("message", "")))
            elif r.get("verdict") == IN_BAND:
                inband[side].append((name, seed, r.get("message", "")))
            if r.get("gap_open"):
                gapopen[side].append((name, seed, r["gap_open"]))
            if r.get("numeric_point_off"):
                pointoff[side].append((name, seed, r["numeric_point_off"]["miss"]))
            died = crash_msg(r)
            if died:  # counted as unsolved in the times, and reported like a wrong answer
                crash[side].append((name, seed, died))
            lost = invalid_msg(r)
            if lost:
                invalid[side].append((name, seed, lost))
            solved[side] += ok
            if (name, seed) in void:
                continue
            times[side][name].append(min(r["time"], args.time_limit) if ok else args.time_limit)
            if r.get("primal_integral") is not None:
                pint[side][name].append(r["primal_integral"])
            if r.get("ref_objective") is not None:
                z = r.get("objective_recomputed", r.get("objective"))
                # in band: better than the reference, so no gap (it would count as the other side's gain)
                fgap[side][name].append(0.0 if r.get("verdict") == IN_BAND else primal_gap(z, r["ref_objective"]))
            if args.bounds:
                z = r.get("objective_recomputed", r.get("objective"))
                bruns[side][name].append({"seed": seed, "solved": bool(ok), "objective": z, "bound": r.get("bound"),
                                          "ref": r.get("ref_objective")})

    out_of = defaultdict(int, left)
    for n, _ in void:
        out_of[n] += 1
    for name, k in out_of.items():
        # A pair left out, or one without a verdict on speed (void_pair): both arms at the instance's mean log time
        # over its pairs that ran (at the limit if none did), so its log-ratio is exactly 0 and the shifted geomeans
        # keep their scale. Only the skipped pairs, from every pair that ran: tools/many.py (many-report, the read the
        # rules take) also counts a left-out pair that ran anyway at 1 and takes the time from the decision seeds, so
        # this summary can differ from it slightly; and its plain interval leaves out the untouched pairs of rule (b2)
        # instead of holding them at 1 (T-0345), so for a job cut with a pre-pass this summary is neither of its
        # readings.
        la, lb = ([math.log(t + 1) for t in times[s].get(name, [])] for s in ("A", "B"))
        m = (sum(la) + sum(lb)) / (len(la) + len(lb)) if la and lb else math.log(args.time_limit + 1)
        for s in ("A", "B"):
            times[s][name] += [math.exp(m) - 1] * k
    names = sorted(set(times["A"]) & set(times["B"]))
    if not names:
        raise SystemExit("[ab] no common instances")
    # Per-instance geometric mean over seeds, then shifted geomean over instances.
    per = {n: (sgm(times["A"][n]), sgm(times["B"][n])) for n in names}
    measured = per
    if args.det:  # untouched pairs at exactly 1 (det_times); also for the families and the largest changes below
        per = det_per(runs, names, args.time_limit)
    a_all = [per[n][0] for n in names]
    b_all = [per[n][1] for n in names]
    rng = random.Random(0)
    ratio, lo, hi = ratio_ci(per, names, rng)

    print()
    if args.det:
        npairs = sum(len(times["A"][n]) for n in names)
        nmore = sum(len(times["A"][n]) > len(seeds) for n in names)
        print(f"instances {len(names)}, {npairs} pairs: {seed_list(seeds)} on all"
              + (f", {seed_list(more)} on {nmore}" if more else "")
              + f"   (time limit {args.time_limit:g}s, threads {args.threads}, deterministic)")
    else:
        npairs = len(names) * len(seeds) - sum(left.values())
        print(f"instances {len(names)} x seeds {len(seeds)}   (time limit {args.time_limit:g}s, threads {args.threads})"
              + (f"; {sum(left.values())} pairs of {len(left)} instances left out by tools/many_cut.py, counted at "
                 "a ratio of 1 here (not the rules' read: many-report's plain interval leaves out the untouched "
                 "ones, T-0345)" if left else ""))
    for side in ("A", "B"):
        print(f"  {side}: solved {solved[side]}/{npairs}  wrong {len(wrong[side])}, in band {len(inband[side])}  "
              f"CRASH {len(crash[side])}  INVALID {len(invalid[side])}  gap open {len(gapopen[side])}  "
              f"numeric point off {len(pointoff[side])}  "
              f"shifted geomean {sgm(a_all if side == 'A' else b_all):.3f}s")
    if void:
        print(void_line(void))
    if lost_line(invalid, npairs):
        print(lost_line(invalid, npairs))
    verdict = "FASTER" if hi < 1.0 else "SLOWER" if lo > 1.0 else "no significant difference"
    print(f"  ratio B/A of shifted geomeans: {ratio:.3f}   90% CI [{lo:.3f}, {hi:.3f}]  -> B is {verdict}"
          + not_a_pass(wrong, crash, invalid))
    machines = (machine_report(runs, names, args.time_limit, not args.det, serial=args.queue_serial)
                if args.queue else None)
    det = None
    if args.det:
        mr, mlo, mhi = ratio_ci(measured, names, random.Random(0))
        print(f"  (untouched pairs at exactly 1; as measured: {mr:.3f}   [{mlo:.3f}, {mhi:.3f}])")
        det = det_report(runs, names, seeds, more, sampled, args)
        det["measured"] = {"ratio": mr, "ci90": [mlo, mhi]}
        t_end = time.time()
        det["wall_min"] = {"first": (t_first - t_start) / 60, "more": (t_end - t_first) / 60,
                           "total": (t_end - t_start) / 60}
        print(f"\nwall time: {det['wall_min']['total']:.1f} min ({seed_list(seeds)} {det['wall_min']['first']:.1f}"
              + (f", {seed_list(more)} {det['wall_min']['more']:.1f}" if more else "") + ")")

    fam = defaultdict(list)
    for n in names:
        fam[family(n)].append(n)
    print("\nper family (B/A ratio of shifted geomeans):")
    for f in sorted(fam):
        fa = sgm([per[n][0] for n in fam[f]])
        fb = sgm([per[n][1] for n in fam[f]])
        print(f"  {f:14s} {len(fam[f]):3d} inst  A {fa:8.3f}s  B {fb:8.3f}s  ratio {(fb + 1) / (fa + 1):.3f}")

    changes = sorted(names, key=lambda n: (per[n][1] + 1) / (per[n][0] + 1))
    print("\nlargest speedups:")
    for n in changes[:5]:
        print(f"  {n:34s} A {per[n][0]:8.2f}s  B {per[n][1]:8.2f}s")
    print("largest slowdowns:")
    for n in changes[::-1][:5]:
        print(f"  {n:34s} A {per[n][0]:8.2f}s  B {per[n][1]:8.2f}s")

    primal = None
    pnames = sorted(n for n in names if pint["A"][n] and pint["B"][n])
    if args.primal and pnames:
        pa = {n: sum(pint["A"][n]) / len(pint["A"][n]) for n in pnames}
        pb = {n: sum(pint["B"][n]) / len(pint["B"][n]) for n in pnames}
        ma, mb = sum(pa.values()) / len(pnames), sum(pb.values()) / len(pnames)
        diffs = []
        for _ in range(2000):
            sample = [rng.choice(pnames) for _ in pnames]
            diffs.append(sum(pb[n] - pa[n] for n in sample) / len(sample))
        diffs.sort()
        plo, phi = diffs[int(0.05 * len(diffs))], diffs[int(0.95 * len(diffs))]
        primal = {"A": ma, "B": mb, "diff": mb - ma, "ci90": [plo, phi], "instances": len(pnames)}
        print(f"\nprimal integral / time limit (mean over {len(pnames)} instances with a reference objective):")
        print(f"  A {ma:.4f}  B {mb:.4f}  B - A {mb - ma:+.4f}   90% CI [{plo:+.4f}, {phi:+.4f}]")
        ch = sorted(pnames, key=lambda n: pb[n] - pa[n])
        print("  largest improvements: " + ", ".join(f"{n} {pa[n]:.3f}->{pb[n]:.3f}" for n in ch[:5] if pb[n] < pa[n]))
        print("  largest losses:       " + ", ".join(f"{n} {pa[n]:.3f}->{pb[n]:.3f}" for n in ch[::-1][:5] if pb[n] > pa[n]))

    final = None
    fnames = sorted(n for n in names if fgap["A"][n] and fgap["B"][n])
    if args.primal and fnames:
        # The primal gap of the final solution (0 at the reference objective, 1 without a solution), mean over
        # seeds: what a time-limited run delivers. Instances differing by less than 1e-6 count as equal.
        fa = {n: sum(fgap["A"][n]) / len(fgap["A"][n]) for n in fnames}
        fb = {n: sum(fgap["B"][n]) / len(fgap["B"][n]) for n in fnames}
        ma, mb = sum(fa.values()) / len(fnames), sum(fb.values()) / len(fnames)
        diffs = []
        for _ in range(2000):
            sample = [rng.choice(fnames) for _ in fnames]
            diffs.append(sum(fb[n] - fa[n] for n in sample) / len(sample))
        diffs.sort()
        flo, fhi = diffs[int(0.05 * len(diffs))], diffs[int(0.95 * len(diffs))]
        b_better = sum(fb[n] < fa[n] - 1e-6 for n in fnames)
        a_better = sum(fa[n] < fb[n] - 1e-6 for n in fnames)
        final = {"A": ma, "B": mb, "diff": mb - ma, "ci90": [flo, fhi], "instances": len(fnames),
                 "b_better": b_better, "a_better": a_better, "per_instance": {n: (fa[n], fb[n]) for n in fnames}}
        print(f"\nfinal primal gap (mean over {len(fnames)} instances with a reference objective):")
        print(f"  A {ma:.5f}  B {mb:.5f}  B - A {mb - ma:+.5f}   90% CI [{flo:+.5f}, {fhi:+.5f}]   "
              f"B better on {b_better}, A better on {a_better}")
        ch = sorted(fnames, key=lambda n: fb[n] - fa[n])
        print("  largest improvements: " + ", ".join(f"{n} {fa[n]:.4f}->{fb[n]:.4f}" for n in ch[:5] if fb[n] < fa[n] - 1e-6))
        print("  largest losses:       " + ", ".join(f"{n} {fa[n]:.4f}->{fb[n]:.4f}" for n in ch[::-1][:5] if fb[n] > fa[n] + 1e-6))

    bounds = None
    if args.bounds:
        # The instances the time ratio does not see (both sides at the limit), then those one side solves and the
        # other never: there the solved side's gap is 0, and the other side's says how far it got.
        kept = [n for n in names if bruns["A"][n] and bruns["B"][n]]  # not one whose every pair is void
        never = {side: {n for n in kept if not any(r["solved"] for r in bruns[side][n])} for side in ("A", "B")}
        unsolved = sorted(never["A"] & never["B"])
        one = sorted(never["A"] ^ never["B"])
        print("\nbounds at the time limit: gap = |objective - bound| / |objective| (1 without a solution), bound gap "
              "= |bound - reference objective| / |reference objective|; both capped at 1, mean over seeds")
        bounds = {"runs": {side: {n: bruns[side][n] for n in names} for side in ("A", "B")},
                  "unsolved": bounds_block("unsolved in every run of both sides",
                                           unsolved, bruns),
                  "one_side": bounds_block("solved by one side only "
                                           f"(A only {len(never['B'] - never['A'])}, B only "
                                           f"{len(never['A'] - never['B'])})", one, bruns)}

    report_failures(wrong, crash, inband, invalid)
    if args.out:
        Path(args.out).write_text(json.dumps({
            "a": args.a, "b": args.b, "a_args": args.a_args, "b_args": args.b_args, "seeds": seeds,
            # what tools/many.py checks before it takes this file as another job's pre-pass (T-0224), and what
            # --pool compares (identity; T-0815)
            "setup": {"a_env": args.a_env, "b_env": args.b_env, "set": args.set, **ids,
                      **({"a_commit": args.a_commit, "b_commit": args.b_commit} if args.queue else {}),
                      **({"starts": [args.starts, args.b_starts]} if args.starts or args.b_starts else {}),
                      "settings": settings_of([m for r in results for m in r.get("metas") or
                                               ([r["meta"]] if "meta" in r else [])])},
            "ratio": ratio, "ci90": [lo, hi], "per_instance": per, "wrong": wrong, "in_band": inband,
            "crash": crash, "invalid": invalid, "gap_open": gapopen,
            "numeric_point_off": pointoff, "void": sorted(void), "solved": solved,
            **({"primal": primal} if primal else {}), **({"final_gap": final} if final else {}),
            **({"bounds": bounds} if bounds else {}), **({"det": det} if det else {}),
            **({"queue": machines} if machines else {})}, indent=1))
    sys.exit(1 if not_a_pass(wrong, crash, invalid) else 0)


if __name__ == "__main__":
    main()
