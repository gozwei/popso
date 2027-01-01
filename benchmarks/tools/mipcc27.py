#!/usr/bin/env python3
"""The 50 public models of the 2027 MIP competition (github.com/mixedinteger/MIPcc27, public_set/; CC0 1.0), all of
them infeasible: downloads them, runs popso on them, and prints which it proves infeasible and at what Work and time.

    python3 benchmarks/tools/mipcc27.py download                     # 43 MB -> benchmarks/miplib/mipcc27-01.mps.gz, ...
    python3 benchmarks/tools/mipcc27.py run --solver build/popso     # seed 1 on all, seeds 2 and 3 on those it leaves
    python3 benchmarks/tools/mipcc27.py run --solver build/popso mipcc27-06 mipcc27-23
    python3 benchmarks/tools/mipcc27.py table RESULTS ...            # the same table from run.py's result files or folders

Model n of the competition is mipcc27-<n in two digits> here. The files go to benchmarks/miplib/ (not committed), the
folder that work trees and test machines already share. The set file is sets/mipcc27_infeasible.txt; the reference,
reference/mipcc27_infeasible.json, has each model's status (infeasible), size, and the SHA-256 that a download must
have (from the commit of the competition's repository named there).

`run` calls run.py once a seed: deterministic mode, so that Work and nodes repeat on machines of one kind; the time
is the machine's. A model counts as proved only when popso says INFEASIBLE. An answer with a solution is WRONG here,
whatever its status (exit status 1); a time, work or memory limit without one is "not proved".
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent
REFERENCE = BENCH / "reference" / "mipcc27_infeasible.json"
DATA = BENCH / "miplib"
URL = "https://raw.githubusercontent.com/mixedinteger/MIPcc27/{commit}/public_set/{n}.mps.gz"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(ref, out):
    """Fetches the models that are missing or differ from the reference's SHA-256; returns how many failed."""
    out.mkdir(parents=True, exist_ok=True)
    failed = fetched = 0
    for name, e in ref["instances"].items():
        dest = out / f"{name}.mps.gz"
        if dest.exists() and sha256(dest) == e["sha256"]:
            continue
        url = URL.format(commit=ref["meta"]["commit"], n=int(name.rsplit("-", 1)[1]))
        part = dest.with_name(dest.name + ".part")
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "milp-solver-benchmarks/1.0"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    part.write_bytes(r.read())
                if sha256(part) != e["sha256"]:
                    raise OSError("the file's SHA-256 is not the reference's")
                part.replace(dest)
                fetched += 1
                break
            except OSError as err:  # (urllib's errors are OSErrors)
                part.unlink(missing_ok=True)
                print(f"{name}: {err}", file=sys.stderr)
                time.sleep(2 * attempt)
        else:
            failed += 1
    print(f"{len(ref['instances'])} models: {fetched} downloaded, {failed} failed, the others were there ({out})")
    return failed


def read_results(paths):
    """run.py's result files (or folders of them) -> {model: {seed: record}}."""
    files = []
    for p in map(Path, paths):
        files += sorted(p.rglob("*.json")) if p.is_dir() else [p]
    runs = {}
    for f in files:
        d = json.loads(f.read_text())
        if "results" not in d:
            continue
        words = shlex.split(d["meta"]["solver"])
        seed = int(words[words.index("--seed") + 1]) if "--seed" in words else 0
        for r in d["results"]:
            if seed in runs.setdefault(r["instance"], {}):
                raise SystemExit(f"{r['instance']}, seed {seed}: two results (the second in {f})")
            runs[r["instance"]][seed] = r
    return runs


def verdict(r):
    """proved, WRONG, failed (a crash, an error) or not proved."""
    if r["class"] == "WRONG" or r.get("objective") is not None:
        return "WRONG"
    if r["status"] == "infeasible":
        return "proved"
    return "not proved" if r["class"] in ("unsolved", "memlimit") else "failed"


def table(ref, runs):
    """Prints a line a run and the counts; returns the number of wrong and failed runs."""
    print(f"{'model':<11} {'columns':>8} {'rows':>8} {'integer':>8} {'seed':>4}  {'verdict':<10} {'status':<13} "
          f"{'Work':>14} {'nodes':>9} {'time':>8}")
    groups, bad = {"on every seed run": [], "on some seeds": [], "on no seed": []}, []
    for name in sorted(runs):
        e = ref["instances"].get(name)
        if e is None:
            raise SystemExit(f"{name} is not a model of this set")
        said = []
        for seed, r in sorted(runs[name].items()):
            v = verdict(r)
            said.append(v)
            if v in ("WRONG", "failed"):
                bad.append(f"{name} (seed {seed}, {v}: {r['status']})")

            def num(key):
                return f"{r[key]:,}" if r.get(key) is not None else "-"
            print(f"{name:<11} {e['num_vars']:>8} {e['num_cons']:>8} {e['num_integers'] / e['num_vars']:>8.1%} "
                  f"{seed:>4}  {v:<10} {str(r['status']):<13} {num('work'):>14} {num('nodes'):>9} {r['time']:>7.1f}s")
        n = said.count("proved")
        key = "on every seed run" if n == len(said) else "on some seeds" if n else "on no seed"
        groups[key].append(f"{name.rsplit('-', 1)[1]} ({n} of {len(said)})")
    print(f"\n{len(runs)} of the set's {len(ref['instances'])} models; proved infeasible:")
    for key, names in groups.items():
        print(f"  {key}: {len(names)}" + (f": {', '.join(names)}" if names else ""))
    print(f"wrong or failed runs: {len(bad)}" + (f": {'; '.join(bad)}" if bad else ""))
    return len(bad)


def run(ref, args):
    names = args.models or list(ref["instances"])
    unknown = [n for n in names if n not in ref["instances"]]
    if unknown:
        raise SystemExit(f"not a model of this set: {', '.join(unknown)}")
    missing = [n for n in names if not (DATA / f"{n}.mps.gz").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} model file(s) missing: python3 benchmarks/tools/mipcc27.py download")
    out = Path(args.out_dir or BENCH / "results" / f"mipcc27-{dt.datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}")
    if list(out.glob("*.json")):
        raise SystemExit(f"{out} has results already")
    for i, seed in enumerate(args.seeds):
        if i:  # the later seeds only where the first one gave no proof
            first = read_results([out])
            names = [n for n in names if verdict(first[n][args.seeds[0]]) != "proved"]
        if not names:
            break
        cmd = [sys.executable, str(BENCH / "run.py"), "--solver", f"{args.solver} --deterministic --seed {seed}",
               "-t", f"{args.time_limit:g}", "--threads", str(args.threads), "--work-limit", f"{args.work_limit:.15g}",
               "--mem-limit", str(args.mem_limit), "--reference", str(REFERENCE), "--out-dir", str(out),
               "--tag", f"seed{seed}"] + [str(DATA / f"{n}.mps.gz") for n in names]
        rc = subprocess.run(cmd).returncode
        if rc not in (0, 1):  # (1: a wrong answer or a crash, which the table has)
            raise SystemExit(f"run.py ended with {rc}")
    print()
    return table(ref, read_results([out]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("download", help="fetch the models that are missing")
    p.add_argument("--out", type=Path, default=DATA, help="the folder (default benchmarks/miplib)")
    p = sub.add_parser("run", help="run popso and print the table")
    p.add_argument("--solver", required=True, help="popso's binary, with options if any")
    p.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[1, 2, 3],
                   help="the first on every model, the others where the first gave no proof (default 1,2,3)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--work-limit", type=float, default=2e10, help="Work a run may take (default 2e10)")
    p.add_argument("-t", "--time-limit", type=float, default=3600.0, help="seconds a run may take (default 3600)")
    p.add_argument("--mem-limit", type=int, default=3000, help="MB (default 3000)")
    p.add_argument("--out-dir", help="folder for run.py's result files (default: a new one in benchmarks/results)")
    p.add_argument("models", nargs="*", help="names (default: all 50)")
    p = sub.add_parser("table", help="print the table of finished runs")
    p.add_argument("results", nargs="+", help="run.py's result files, or folders of them")
    args = ap.parse_args(argv)
    ref = json.loads(REFERENCE.read_text())
    if args.what == "download":
        bad = download(ref, args.out)
    elif args.what == "run":
        bad = run(ref, args)
    else:
        bad = table(ref, read_results(args.results))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
