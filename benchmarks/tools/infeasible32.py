#!/usr/bin/env python3
"""Mittelmann's infeasible MILP benchmark (sets/infeasible32.txt): 32 MIPLIB 2017 collection models, none with a
solution. Writes the job-queue units that run popso on them, and reads the logs of such a run.

    python3 benchmarks/miplib/download.py --infeasible32          # 124 MB -> benchmarks/miplib/<name>.mps.gz
    python3 benchmarks/tools/infeasible32.py units > units.jsonl  # one unit a model: seeds 1 to 3 (tools/jobq.py)
    python3 benchmarks/tools/infeasible32.py read FOLDER ...      # job folders, or <model>[.<arm>].s<seed>.log files

A run is 4 threads, --deterministic, --work-limit 1e11. The reader's table has a line a model with the status of
each seed, then "proved: N of 96 runs" (32 models x seeds 1 to 3): a run is proved when its status is INFEASIBLE and
its log reports no point. A run that reports a point, or ends OPTIMAL or UNBOUNDED, is a wrong answer: it is printed
as WRONG and makes the exit status 1. A missing run is not proved. Logs named <model>.<arm>.s<seed>.log are counted
arm by arm; of two logs of one arm, model and seed the later one in the arguments counts, but a WRONG in either is
printed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent
SET = BENCH / "sets" / "infeasible32.txt"
SEEDS = (1, 2, 3)
# These two need more than 3000 MB (at 3000 they end MEMORY_LIMIT, or earlier than the Work limit).
BIG = {"neos-2075418-temuka", "neos-5157194-moruya"}
LOG_NAME = re.compile(r"(?P<model>.+?)(?:\.(?P<arm>[A-Za-z][\w-]*))?\.s(?P<seed>\d+)\.log")


def models():
    lines = (ln.split("#", 1)[0].strip() for ln in SET.read_text().splitlines())
    return [Path(ln).name.removesuffix(".mps.gz") for ln in lines if ln]


def units():
    """One unit a model: fetches the file into a folder the node keeps, then runs seeds 1 to 3."""
    out = []
    for m in models():
        mem_limit, mb = (8192, 10800) if m in BIG else (3000, 4500)
        cmd = (f'd="$HOME/popso-bench/infeasible32"; '
               f'python3 benchmarks/miplib/download.py --infeasible32 --out "$d" {m} || exit 9; '
               f'for s in 1 2 3; do L="$POPSO_UNIT_OUT/{m}.s$s.log"; '
               f'build/popso "$d/{m}.mps.gz" --threads 4 --deterministic --seed $s --work-limit 1e11 '
               f'--time-limit 600 --mem-limit {mem_limit} > "$L" 2>&1; echo "== {m} s$s exit $?"; '
               f'grep -E "^(Status|Objective|Work|Nodes): " "$L"; done; true')
        out.append({"cmd": cmd, "threads": 4, "mb": mb, "timeout": 2400, "label": m, "run": None})
    return out


def read_log(path):
    """One run's log -> (status or None, the reported objective or None)."""
    text = Path(path).read_text(errors="replace")
    status = re.findall(r"^Status: *(\S+)", text, re.M)
    points = [v for v in re.findall(r"^Objective: *(\S+)", text, re.M) if v != "-"]
    return status[-1] if status else None, points[-1] if points else None


def is_wrong(status, point):
    return point is not None or status in ("OPTIMAL", "UNBOUNDED")


def collect(paths):
    """Logs of the set's models -> ({arm: {(model, seed): (status, point)}}, [a line per wrong answer])."""
    known = set(models())
    arms, wrong = {}, []
    for p in map(Path, paths):
        for f in sorted(p.rglob("*.log")) if p.is_dir() else [p]:
            name = LOG_NAME.fullmatch(f.name)
            if not name or name["model"] not in known or int(name["seed"]) not in SEEDS:
                if not p.is_dir():
                    raise SystemExit(f"{f}: not a log of a model of the set and a seed 1 to 3")
                continue
            status, point = read_log(f)
            arm, key = name["arm"] or "", (name["model"], int(name["seed"]))
            arms.setdefault(arm, {})[key] = (status, point)
            if is_wrong(status, point):
                wrong.append(f"WRONG: {name['model']} seed {key[1]}{f' arm {arm}' if arm else ''}: "
                             f"status {status or 'none'}, objective {point or '-'} ({f})")
    return arms, wrong


def table(runs):
    """One arm's runs -> (the table's lines, proved runs)."""
    lines, proved = [], 0
    for m in models():
        shown = []
        for s in SEEDS:
            if (m, s) not in runs:
                shown.append("no log")
                continue
            status, point = runs[m, s]
            if is_wrong(status, point):
                shown.append("WRONG")
            else:
                shown.append(status or "no status")
                proved += status == "INFEASIBLE"
        lines.append(f"{m:24} " + "  ".join(f"{x:15}" for x in shown).rstrip())
    return lines, proved


def read(paths):
    arms, wrong = collect(paths)
    if not arms:
        print("no logs of the set found", file=sys.stderr)
        return 2
    total = len(models()) * len(SEEDS)
    for arm in sorted(arms):
        lines, proved = table(arms[arm])
        if arm:
            print(f"arm {arm}")
        print(f"{'model':24} " + "  ".join(f"{f'seed {s}':15}" for s in SEEDS).rstrip())
        print("\n".join(lines))
        print(f"proved: {proved} of {total} runs" + (f" (arm {arm})" if arm else ""))
    print("\n".join(wrong) if wrong else "no point reported")
    return 1 if wrong else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("units", help="print the units of a job, one JSON line each")
    sub.add_parser("read", help="table and count of a run's logs").add_argument("paths", nargs="+")
    args = ap.parse_args(argv)
    if args.command == "units":
        print("\n".join(json.dumps(u) for u in units()))
        return 0
    return read(args.paths)


if __name__ == "__main__":
    sys.exit(main())
