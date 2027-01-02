#!/usr/bin/env python3
"""The same LP solved again after small changes: seconds a re-solve for popso from Python, popso from C, popso's loaded
LP (popso_lp of the C interface) and HiGHS.

    .venv/bin/python benchmarks/tools/lp_resolve.py                  # both LPs, about 2 minutes
    .venv/bin/python benchmarks/tools/lp_resolve.py --build DIR      # another build folder than build/
    .venv/bin/python benchmarks/tools/lp_resolve.py --lp 6:20        # one LP: areas:changes

Programs that plan in steps (Benders, column generation, rolling plans) solve nearly the same LP many times. The two
LPs here are one week of a small power system, hour by hour, with 6 areas (7,026 rows, 12,096 columns, 20 changes) and
with 30 (35,130 rows, 60,480 columns, 8 changes): see week(). The changes are in turns new capacities for three plants
(the upper bounds of 504 columns) and a new demand in every area and hour (the sides of 1,008 or 5,040 rows).

Each LP is written as an MPS file and its changes as a text file (lp_resolve.c has the format), and all four read
these files: popso's Python package (python/popso of this checkout) and the C program lp_resolve.c, built here with cc,
both with the shared library of --build, and HiGHS through highspy. popso's solve starts from nothing every time; in
popso's loaded LP (the C program again) and in HiGHS the basis stays loaded between the solves. Each runs in a process
of its own, with one thread and otherwise default settings. The solve's time is that of the call that solves, until the
program has the objective: popso's Python call also builds its lists of values and duals, which it always does. Making
the changes is timed apart. The LPs and the changes are the same in every run, so what differs between runs is the
machine: of each solve the fastest of --runs counts, and the table has the mean over the changes. "cores" is processor
time / time over all re-solves.

After every change the solvers must all say optimal and their objectives agree to 1e-7 (relative), in every run; if not,
the change is named and the exit status is 1. Needs numpy and highspy at the versions of benchmarks/requirements.txt.
On a shared development machine the program takes a benchmark slot first (tools/bench_slot.py, where there is one).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks"
AGREE = 1e-7  # relative difference of the objectives that is still the same answer
HOURS = 168
SOLVERS = {"python": "popso, Python", "c": "popso, C", "loaded": "popso, loaded", "highs": "HiGHS"}
LABELS = {"capacities": "new capacities", "demand": "new demand"}


# ---- the LPs

def week(areas, count):
    """One week of a power system with `areas` areas, hour by hour: (columns, rows, changes).

    Each area has five plants of rising cost, a store (turbine, pump, level), unmet demand at a high price and spilled
    energy; lines join it to the next area and the one after. Rows: the balance of each area and hour, the store's
    level from hour to hour (the last hour is followed by the first), and how fast a plant may change its output.

    columns: [cost, lower, upper]; rows: ({column: coefficient}, lower, upper);
    changes: (label, [(C or R, index, lower, upper)])."""
    import numpy as np
    rng = np.random.default_rng(7)
    columns, rows = [], []

    def hourly(cost, lower, upper):
        """A new column for every hour; returns their numbers."""
        columns.extend([float(cost), float(lower), float(upper)] for _ in range(HOURS))
        return range(len(columns) - HOURS, len(columns))

    peak = rng.integers(3000, 9000, areas)
    hour = np.arange(HOURS)
    shape = (0.72 + 0.18 * np.sin((hour % 24 - 7) * math.pi / 12) + 0.05 * np.cos(hour / HOURS * 2 * math.pi))
    demand = (peak[:, None] * shape * (1 + 0.03 * rng.standard_normal((areas, HOURS)))).round(1)
    capacity = (peak[:, None] * np.array([0.35, 0.25, 0.2, 0.15, 0.1])).round(0)
    fuel = (np.array([12, 31, 47, 78, 140]) + rng.normal(0, 2, (areas, 5))).round(2)

    plants = [[hourly(fuel[a, k], 0, capacity[a, k]) for k in range(5)] for a in range(areas)]
    turbine = [hourly(0.5, 0, 0.12 * p) for p in peak]
    pump = [hourly(0.2, 0, 0.10 * p) for p in peak]
    level = [hourly(0, 0, 0.9 * p) for p in peak]
    unmet = [hourly(10000, 0, math.inf) for _ in peak]
    spill = [hourly(0.1, 0, math.inf) for _ in peak]
    lines = [(a, (a + step) % areas, hourly(0.01, -700, 700)) for a in range(areas) for step in (1, 2) if areas > step]

    balance = []  # the rows of the demand, area by area
    for a in range(areas):
        for h in range(HOURS):
            row = {plant[h]: 1.0 for plant in plants[a]}
            row.update({turbine[a][h]: 1.0, pump[a][h]: -1.0, unmet[a][h]: 1.0, spill[a][h]: -1.0})
            row.update({flow[h]: -1.0 if start == a else 1.0 for start, end, flow in lines if a in (start, end)})
            balance.append(len(rows))
            rows.append((row, float(demand[a, h]), float(demand[a, h])))
            rows.append(({level[a][h]: 1.0, level[a][h - 1]: -1.0, turbine[a][h]: 1.0, pump[a][h]: -0.78}, 0.0, 0.0))
        for plant, most, share in zip(plants[a], capacity[a], (0.04, 0.12, 0.25, 0.5, 1.0)):
            ramp = float(share * most)
            rows.extend(({plant[h]: 1.0, plant[h - 1]: -1.0}, -ramp, ramp) for h in range(1, HOURS))

    changes = []
    for i in range(count):
        if i % 2 == 0:
            new = {}  # (the same plant may be drawn twice: the last capacity stays)
            for _ in range(3):
                a, k = rng.integers(areas), rng.integers(5)
                most = float(round(capacity[a, k] * rng.uniform(0.6, 1.4)))
                new.update({j: ("C", j, 0.0, most) for j in plants[a][k]})
            changes.append(("capacities", list(new.values())))
        else:
            sides = (demand * (1 + 0.04 * rng.standard_normal(demand.shape)) * rng.uniform(0.95, 1.05)).round(1)
            changes.append(("demand", [("R", i, d, d) for i, d in zip(balance, sides.ravel().tolist())]))
    return columns, rows, changes


def write_mps(path, name, columns, rows):
    """Free MPS with every number in full, so that each reader has the same LP. Column j is Cj, row i is Ri."""
    entries = [[] for _ in columns]
    for i, (row, _, _) in enumerate(rows):
        for j, v in row.items():
            entries[j].append((i, v))
    with open(path, "w") as f:
        f.write(f"NAME {name}\nROWS\n N COST\n")
        f.writelines(f" {'E' if lower == upper else 'L'} R{i}\n" for i, (_, lower, upper) in enumerate(rows))
        f.write("COLUMNS\n")
        for j, (cost, _, _) in enumerate(columns):
            if cost:
                f.write(f" C{j} COST {cost!r}\n")
            f.writelines(f" C{j} R{i} {v!r}\n" for i, v in entries[j])
        f.write("RHS\n")
        f.writelines(f" RHS R{i} {upper!r}\n" for i, (_, _, upper) in enumerate(rows) if upper)
        f.write("RANGES\n")
        f.writelines(f" RNG R{i} {upper - lower!r}\n" for i, (_, lower, upper) in enumerate(rows) if lower != upper)
        f.write("BOUNDS\n")
        for j, (_, lower, upper) in enumerate(columns):
            if lower:
                f.write(f" LO BND C{j} {lower!r}\n")
            if upper < math.inf:
                f.write(f" UP BND C{j} {upper!r}\n")
        f.write("ENDATA\n")


def write_changes(path, changes):
    with open(path, "w") as f:
        for label, new in changes:
            f.writelines(f"{kind} {index} {lower!r} {upper!r}\n" for kind, index, lower, upper in new)
            f.write(f"S {label}\n")


def read_changes(path):
    changes, new = [], []
    for line in open(path):
        kind, *rest = line.split()
        if kind == "S":
            changes.append((rest[0], new))
            new = []
        else:
            new.append((kind, int(rest[0]), float(rest[1]), float(rest[2])))
    return changes


# ---- the solvers, each in a process of its own; the output is that of lp_resolve.c

def replay(changes, change, solve):
    """Solves the LP, then makes each group of changes and solves again; solve() returns (status, objective)."""
    for label, new in [("first", [])] + changes:
        start = time.perf_counter()
        for c in new:
            change(*c)
        changed, cpu = time.perf_counter(), time.process_time()
        status, objective = solve()
        end = time.perf_counter()
        print(f"solve {label} {changed - start:.9f} {end - changed:.9f} {time.process_time() - cpu:.6f} "
              f"{status.replace(' ', '_')} {math.nan if objective is None else objective!r}", flush=True)


def run_python(mps, changes, time_limit, mem_limit):
    sys.path.insert(0, str(ROOT / "python"))
    import popso
    m = popso.read_mps(mps)
    m.set_param("time_limit", time_limit)
    m.set_param("mem_limit", mem_limit)
    columns, rows = m.vars, m.constrs
    print(f"version {popso.version()}\nsize {m.num_constrs} {m.num_vars} {m.num_nonzeros}")

    def change(kind, index, lower, upper):
        if kind == "C":
            columns[index].lb = lower
            columns[index].ub = upper
        else:
            rows[index].set_bounds(lower, upper)

    def solve():
        result = m.solve(threads=1)
        return result.status, result.objective

    replay(changes, change, solve)


def run_highs(mps, changes, time_limit, mem_limit):
    import highspy
    h = highspy.Highs()
    # (HiGHS has no limit on memory for an LP, and its time limit counts all solves of the object together.)
    for option, value in (("output_flag", False), ("threads", 1), ("time_limit", time_limit * (len(changes) + 1))):
        if h.setOptionValue(option, value) != highspy.HighsStatus.kOk:
            raise SystemExit(f"HiGHS does not take {option}={value}")
    if h.readModel(mps) != highspy.HighsStatus.kOk:
        raise SystemExit(f"HiGHS cannot read {mps}")
    print(f"version {h.version()}\nsize {h.getNumRow()} {h.getNumCol()} {h.getNumNz()}")

    def change(kind, index, lower, upper):
        (h.changeColBounds if kind == "C" else h.changeRowBounds)(index, lower, upper)

    def solve():
        h.run()
        return h.modelStatusToString(h.getModelStatus()), h.getInfo().objective_function_value

    replay(changes, change, solve)


def build_c(build, library, out):
    """Compiles lp_resolve.c against the build's shared library; returns the program."""
    program = out / "lp_resolve"
    cmd = shlex.split(os.environ.get("CC", "cc")) + [
        "-std=c99", "-O2", "-Wall", "-Wextra", f"-I{ROOT / 'include'}", str(Path(__file__).with_suffix(".c")),
        str(library), f"-Wl,-rpath,{build}", "-lm", "-o", str(program)]
    if subprocess.run(cmd).returncode:
        raise SystemExit(f"lp_resolve.c was not built: {shlex.join(cmd)}")
    return program


def measure(cmd, env, limit):
    """Runs one solver's process; returns {version, size, solves: [{label, change, solve, cpu, status, objective}]}."""
    try:
        r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, text=True, timeout=limit)
    except subprocess.TimeoutExpired:
        raise SystemExit(f"no end after {limit:.0f} s: {shlex.join(cmd)}") from None
    if r.returncode:
        raise SystemExit(f"exit status {r.returncode}: {shlex.join(cmd)}")
    run = {"solves": []}
    for line in r.stdout.splitlines():
        word, *rest = line.split()
        if word == "solve":
            label, change, solve, cpu, status, objective = rest
            run["solves"].append({"label": label, "change": float(change), "solve": float(solve), "cpu": float(cpu),
                                  "status": status, "objective": float(objective)})
        elif word == "size":
            run["size"] = [int(x) for x in rest]
        elif word == "version":
            run["version"] = rest[0]
        else:
            raise SystemExit(f"not understood: {line!r} from {shlex.join(cmd)}")
    return run


# ---- the checks and the table

def compare(results, labels):
    """What is wrong with the runs {solver: [run]} of one LP (a list of sentences), and the largest relative difference
    of two objectives of the same LP."""
    faults, largest = [], 0.0
    runs = [(SOLVERS[s], run) for s, solver_runs in results.items() for run in solver_runs]
    if len({tuple(run["size"]) for _, run in runs}) > 1:
        faults.append(f"the readers disagree on the size: {[(s, run['size']) for s, run in runs]}")
    if len({run["version"] for s, run in runs if s != SOLVERS["highs"]}) > 1:
        faults.append("Python and C use different versions of popso")
    for s, run in runs:
        if [x["label"] for x in run["solves"]] != labels:
            return faults + [f"{s} has not solved what the others have"], math.nan
    for k, label in enumerate(labels):
        solves = [(s, run["solves"][k]) for s, run in runs]
        where = "the first solve" if k == 0 else f"change {k} ({label})"
        bad = sorted({f"{s} says {x['status']}" for s, x in solves if x["status"].upper() != "OPTIMAL"})
        if bad:
            faults.append(f"{where}: {', '.join(bad)}")
            continue
        # No objective (NaN) is no agreement. Tested before max() and min(), which skip a NaN that is not the first.
        none = sorted({f"{s} {x['objective']}" for s, x in solves if not math.isfinite(x["objective"])})
        if none:
            faults.append(f"{where}: no finite objective: {', '.join(none)}")
            continue
        values = [x["objective"] for _, x in solves]
        difference = (max(values) - min(values)) / max(map(abs, values)) if any(values) else 0.0
        largest = max(largest, difference)
        if difference > AGREE:
            said = sorted({f"{s} {x['objective']:.12g}" for s, x in solves})
            faults.append(f"{where}: the objectives differ by {difference:.1e}: {', '.join(said)}")
    return faults, largest


def summary(runs):
    """The figures of one solver on one LP: of each solve the fastest run, then the mean over the changes."""
    best = [{"label": same[0]["label"], **{key: min(x[key] for x in same) for key in ("solve", "change")}}
            for same in zip(*(run["solves"] for run in runs))]
    again = [x for run in runs for x in run["solves"][1:]]

    def mean(key, label=None):
        values = [x[key] for x in best[1:] if label in (None, x["label"])]
        return sum(values) / len(values) if values else math.nan

    return {**{label: mean("solve", label) for label in LABELS}, "changes": mean("change"), "first": best[0]["solve"],
            "cores": sum(x["cpu"] for x in again) / sum(x["solve"] for x in again)}


def table(figures):
    print(f"  {'seconds':<15}" + "".join(f"{name:>20}" for name in LABELS.values())
          + f"{'first solve':>14}{'the change':>13}{'cores':>8}")
    for solver, f in figures.items():
        cells = ""
        for label in LABELS:
            times = f"{f[label] / figures['highs'][label]:.1f} x" if solver != "highs" else ""
            cells += f"{f[label]:>12.4f} {times:>7}"
        print(f"  {SOLVERS[solver]:<15}{cells}{f['first']:>14.4f}{f['changes']:>13.5f}{f['cores']:>8.2f}")
    print("  (x: times HiGHS's; the change: making it, not part of the solve)")


def pinned(package):
    m = re.search(rf"^{package}==(\S+)", (BENCH / "requirements.txt").read_text(), re.M)
    return m.group(1) if m else None


def load():
    return " ".join(f"{x:.1f}" for x in os.getloadavg())


def lp_size(text):
    m = re.fullmatch(r"(\d+):(\d+)", text)
    if not m or int(m.group(1)) < 1 or int(m.group(2)) < 2:
        raise argparse.ArgumentTypeError(f"{text!r} is not <areas>:<changes>, with 1 area and 2 changes at least")
    return int(m.group(1)), int(m.group(2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", type=Path, default=ROOT / "build", help="popso's build folder (default build)")
    ap.add_argument("--lp", type=lp_size, action="append", metavar="AREAS:CHANGES",
                    help="an LP and its number of changes; may be repeated (default 6:20 and 30:8)")
    ap.add_argument("--runs", type=int, default=3, help="runs of each solver, of which the fastest counts (default 3)")
    ap.add_argument("-t", "--time-limit", type=float, default=300.0, help="seconds a solve may take (default 300)")
    ap.add_argument("--mem-limit", type=int, default=4096, help="MB for popso (default 4096)")
    ap.add_argument("--out", type=Path, help="folder for the files (default: a new one in benchmarks/results)")
    ap.add_argument("--worker", nargs=3, metavar=("SOLVER", "MPS", "CHANGES"), help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.worker:
        solver, mps, changes = args.worker
        run = {"python": run_python, "highs": run_highs}[solver]
        run(mps, read_changes(changes), args.time_limit, args.mem_limit)
        return 0
    if args.runs < 1:
        ap.error("--runs: at least 1")
    slot = ROOT / "tools" / "bench_slot.py"
    if slot.is_file() and "POPSO_BENCH_SLOT" not in os.environ:
        return subprocess.call([sys.executable, str(slot), "--", sys.executable, str(Path(__file__).resolve())]
                               + (sys.argv[1:] if argv is None else argv))

    try:
        import highspy  # noqa: F401
        import numpy
    except ImportError as e:
        raise SystemExit(f"{e}: pip install -r benchmarks/requirements.txt") from None
    build = args.build.resolve()
    library = next((p for p in (build / "libpopso.dylib", build / "libpopso.so") if p.exists()), None)
    if library is None:
        raise SystemExit(f"no libpopso.dylib or libpopso.so in {build}: build popso, or name its folder (--build)")
    out = args.out or BENCH / "results" / f"lp_resolve-{dt.datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}"
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    program = build_c(build, library, out)
    env = {**os.environ, "POPSO_LIBRARY": str(library)}
    limits = ["--time-limit", f"{args.time_limit:g}", "--mem-limit", str(args.mem_limit)]
    before = load()

    report, bad = [], 0
    for areas, count in args.lp or [(6, 20), (30, 8)]:
        name = f"week-{areas}"
        columns, rows, changes = week(areas, count)
        mps, text = out / f"{name}.mps", out / f"{name}.changes"
        write_mps(mps, name, columns, rows)
        write_changes(text, changes)
        worker = [sys.executable, str(Path(__file__).resolve()), *limits, "--worker"]
        c = [str(program), str(mps), str(text), f"{args.time_limit:g}", str(args.mem_limit)]
        commands = {"python": worker + ["python", str(mps), str(text)],
                    "c": c, "loaded": c + ["loaded"],
                    "highs": worker + ["highs", str(mps), str(text)]}
        results = {s: [] for s in SOLVERS}
        for _ in range(args.runs):  # in turns, so that a busy spell of the machine meets all of them
            for s, cmd in commands.items():
                results[s].append(measure(cmd, env, 60 + args.time_limit * (count + 1)))
        faults, largest = compare(results, ["first"] + [label for label, _ in changes])
        figures = {s: summary(runs) for s, runs in results.items()}
        if not report:
            versions = {"popso": results["c"][0]["version"], "highs": results["highs"][0]["version"],
                        "numpy": numpy.__version__, "python": platform.python_version()}
            print(f"popso {versions['popso']} ({library}), HiGHS {versions['highs']}, numpy {versions['numpy']}, "
                  f"Python {versions['python']}, {platform.system()} {platform.machine()}")
            print(f"one thread; of each solve the fastest of {args.runs} run(s), mean over the changes")
            for package, version in (("highspy", versions["highs"]), ("numpy", versions["numpy"])):
                if version != pinned(package):
                    print(f"NOTE: {package} is {version}, benchmarks/requirements.txt has {pinned(package)}")
        size = results["c"][0]["size"]
        print(f"\n{name}: {size[0]:,} rows, {size[1]:,} columns, {size[2]:,} nonzeros, {count} changes")
        table(figures)
        if faults:
            print(f"  FAILED: {len(faults)} fault(s)\n    " + "\n    ".join(faults))
        else:
            print(f"  objectives: all {count + 1} agree (relative difference <= {largest:.0e}, {AGREE:.0e} allowed)")
        sys.stdout.flush()
        bad += len(faults)
        report.append({"name": name, "areas": areas, "changes": count, "size": size, "figures": figures,
                       "faults": faults, "largest_difference": largest, "runs": results})
    after = load()
    print(f"\nload of the machine (1, 5, 15 minutes), {os.cpu_count()} cores: {before} before, {after} after")
    result = out / "lp_resolve.json"
    result.write_text(json.dumps({"meta": {"date": f"{dt.datetime.now():%Y-%m-%d %H:%M}", "versions": versions,
                                           "library": str(library), "runs": args.runs, "load_before": before,
                                           "load_after": after, "cores": os.cpu_count()}, "lps": report}, indent=1))
    print(f"every solve's times: {result}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
