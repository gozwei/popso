#!/usr/bin/env python3
"""Download a curated subset of MIPLIB 2017 into benchmarks/miplib/.

    .venv/bin/python benchmarks/miplib/download.py               # the subset
    .venv/bin/python benchmarks/miplib/download.py air05 pk1     # specific ones
    .venv/bin/python benchmarks/miplib/download.py --wide        # 106-instance wide set
    .venv/bin/python benchmarks/miplib/download.py --candidates  # wider pool used
                                                                 # for selection
    .venv/bin/python benchmarks/miplib/download.py --benchmark   # full benchmark set (240),
                                                                 # kept as .mps.gz (~640 MB)
    .venv/bin/python benchmarks/miplib/download.py --benchmark pk1 neos5   # some of them
    .venv/bin/python benchmarks/miplib/download.py --infeasible32  # Mittelmann's 32 infeasible models
                                                                 # (sets/infeasible32.txt), kept as .mps.gz
    .venv/bin/python benchmarks/miplib/download.py --heldout     # the held-out set, kept as .mps.gz
                                                                 # (rules: benchmarks/README.md)
    .venv/bin/python benchmarks/miplib/download.py --solu-only   # refresh json
    .venv/bin/python benchmarks/miplib/download.py --solu-only --benchmark  # + .gz sizes (HEAD)

Instances are fetched from https://miplib.zib.de/WebData/instances/<name>.mps.gz.
The subset / wide / candidate sets are decompressed to <name>.mps (historical;
their set files name .mps); the benchmark set (sets/miplib_benchmark.txt) and
sets/infeasible32.txt are kept gzipped: popso and lib/mps.py read .mps.gz directly.  The site publishes
no checksums: a download is accepted when its byte count matches the HTTP
Content-Length and the size recorded in miplib_solu.json (`gz_bytes`, from a
HEAD request) and the whole gzip stream decompresses with valid CRCs; existing
files are skipped when their size matches (--verify: also re-check the CRC).
The held-out set (sets/heldout.txt: models of MIPLIB 2010, 2003 and 3.0) comes
from the addresses recorded in reference/heldout_solu.json and is accepted only
with the size and the SHA-256 recorded there.
The directory benchmarks/miplib/ is gitignored except for this script.

Known optimal / best objective values come from the official .solu file and
are written to benchmarks/reference/miplib_solu.json (committed), together
with the HiGHS times measured when the subset was chosen (see SUBSET below).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
SOLU_JSON = BENCH / "reference" / "miplib_solu.json"
BASE = "https://miplib.zib.de"
INSTANCE_URL = BASE + "/WebData/instances/{name}.mps.gz"
SOLU_URL = BASE + "/downloads/miplib2017-v37.solu"
BENCHMARK_LIST_URL = BASE + "/downloads/benchmark-v2.test"  # source of sets/miplib_benchmark.txt
BENCHMARK_SET = BENCH / "sets" / "miplib_benchmark.txt"
INFEASIBLE32_SET = BENCH / "sets" / "infeasible32.txt"
HELDOUT_SET = BENCH / "sets" / "heldout.txt"
HELDOUT_JSON = BENCH / "reference" / "heldout_solu.json"  # status, objective, url, gz_bytes, sha256 of each model
sys.path.insert(0, str(BENCH))
from lib.solu import load_corrections, parse_solu  # noqa: E402  (corrections: miplib/solu_corrections.txt)


def set_names(path: Path):
    """The instance names of a set file (one path a line, # starts a comment)."""
    out = []
    for ln in path.read_text().splitlines():
        ln = ln.split("#", 1)[0].strip()
        if ln:
            out.append(Path(ln).name.removesuffix(".gz").removesuffix(".mps"))
    return out


def benchmark_names():
    """The 240 instances of the official benchmark set (sets/miplib_benchmark.txt)."""
    return set_names(BENCHMARK_SET)


# Chosen subset (48): MIPLIB 2017 *benchmark* set, status "easy", <= 150k
# nonzeros, and solved to optimality (or infeasibility) by HiGHS 1.15
# single-threaded (gap 1e-9) within ~2 min on an Apple M-series machine
# (0.1 s .. 130 s; measured times in reference/miplib_solu.json).  All 128
# CANDIDATES were tried with a 120-300 s limit; the rest timed out.
# Caveat: on binkar10_1 HiGHS reports 6742.20 although the optimum is 6741.38.
SUBSET = [
    "air05", "app1-1", "beasleyC3", "binkar10_1", "cbs-cta", "cod105",
    "dano3_3", "decomp2", "drayage-100-23", "drayage-25-23", "eil33-2", "enlight_hard",
    "exp-1-500-5-5", "fiball", "h80x6320d", "irp", "mas76", "mc11",
    "mik-250-20-75-4", "mzzv11", "n5-3", "neos-1171448", "neos-1445765", "neos-1582420",
    "neos-2978193-inde", "neos-3083819-nubu", "neos-3381206-awhea", "neos-3627168-kasai", "neos-827175", "neos-911970",
    "neos-950242", "neos17", "neos5", "neos859080", "ns1208400", "nu25-pr12",
    "p200x1188c", "pg", "piperout-08", "piperout-27", "qap10", "rmatr100-p10",
    "roll3000", "seymour1", "sp150x300d", "swath1", "swath3", "timtab1",
]

# Wider pool from which SUBSET was chosen (benchmark set, easy, <= 150k nnz).
CANDIDATES = [
    "markshare_4_0", "gen-ip054", "enlight_hard", "timtab1", "pk1", "gen-ip002", "sp150x300d",
    "neos-3046615-murg", "neos859080", "neos-3754480-nidda", "mas76", "neos-2657525-crna", "mas74",
    "glass4", "exp-1-500-5-5", "neos5", "fhnw-binpack4-4", "supportcase26", "tr12-30",
    "graphdraw-domain", "50v-10", "mad", "ic97_potential", "neos-911970", "assign1-5-8",
    "neos-3381206-awhea", "binkar10_1", "p200x1188c", "gmu-35-40", "neos17", "beasleyC3",
    "neos-3627168-kasai", "pg", "csched008", "mc11", "neos-4338804-snowy", "csched007", "lotsize",
    "pg5_34", "neos-4954672-berkel", "mcsched", "gmu-35-50", "mik-250-20-75-4", "n5-3",
    "uct-subprob", "ran14x18-disj-8", "b1c1s1", "rococoC10-001000", "cost266-UUE", "cvs16r128-89",
    "reblock115", "milo-v12-6-r2-40-1", "rococoB10-011000", "fhnw-binpack4-48", "neos-3024952-loue",
    "nu25-pr12", "qap10", "app1-1", "graph20-20-1rand", "fastxgemm-n2r6s0t2", "neos-5107597-kakapo",
    "neos-4738912-atrato", "bnatt400", "rmatr100-p10", "icir97_tension", "neos-4387871-tavua",
    "sct2", "bppc4-08", "neos-3083819-nubu", "neos-1582420", "bnatt500", "rocI-4-11",
    "peg-solitaire-a3", "supportcase18", "roll3000", "h80x6320d", "traininstance6", "seymour1",
    "swath3", "swath1", "neos-1456979", "neos-1445765", "traininstance2", "drayage-25-23",
    "drayage-100-23", "neos-2978193-inde", "neos-3004026-krka", "nexp-150-20-8-5", "eil33-2",
    "CMS750_4", "piperout-08", "air05", "piperout-27", "dws008-01", "comp21-2idx", "cod105",
    "neos-1171737", "neos-3656078-kumeu", "glass-sc", "decomp2", "cbs-cta", "istanbul-no-cutoff",
    "dano3_3", "dano3_5", "net12", "ns1208400", "comp07-2idx", "wachplan", "neos-3216931-puriri",
    "trento1", "radiationm18-12-05", "irp", "ns1830653", "momentum1", "neos-950242",
    "supportcase40", "fiball", "30n20b8", "neos-827175", "rmatr200-p5", "satellites2-60-fs",
    "unitcal_7", "leo1", "neos-1171448", "brazil3", "neos-5188808-nattai", "mzzv11",
    "chromaticindex512-7",
]

# Wider evaluation set (benchmarks/sets/miplib_wide.txt) = SUBSET + WIDE_EXTRA.
# WIDE_EXTRA: benchmark set, "easy", <= 200k nonzeros, chosen so that HiGHS
# should solve most of them within a few minutes on 4 threads: every CANDIDATE
# that HiGHS 1-thread solved or left with a small gap (< ~10%) at 120 s, plus
# a diverse mix of harder candidates and of the 150k-200k nonzero instances.
# Reference HiGHS/SCIP runs (120 s, --threads 4, but one tree-search worker in
# HiGHS and one thread in SCIP) are in reference/solutions.json.
WIDE_EXTRA = [
    "30n20b8", "50v-10", "app1-2", "blp-ic98", "bppc4-08", "chromaticindex512-7", "CMS750_4",
    "cost266-UUE", "csched007", "csched008", "dano3_5", "fhnw-binpack4-48", "gen-ip054", "germanrr",
    "glass4", "gmu-35-40", "gmu-35-50", "graphdraw-domain", "ic97_potential", "icir97_tension",
    "leo1", "lotsize", "mas74", "mcsched", "milo-v12-6-r2-40-1", "mzzv42z", "n2seq36q",
    "neos-1122047", "neos-1171737", "neos-1456979", "neos-3004026-krka", "neos-3216931-puriri",
    "neos-4338804-snowy", "neos-4387871-tavua", "neos-4738912-atrato", "neos-4954672-berkel",
    "neos-5107597-kakapo", "neos-933966", "neos-960392", "nexp-150-20-8-5", "ns1830653", "pg5_34",
    "pk1", "ran14x18-disj-8", "reblock115", "rmatr200-p5", "rocI-4-11", "rococoB10-011000",
    "rococoC10-001000", "sct2", "supportcase18", "supportcase26", "supportcase40", "tr12-30",
    "trento1", "uct-subprob", "unitcal_7", "wachplan",
]


def fetch(url, dest: Path, retries=3):
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "milp-solver-benchmarks/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                ctype = r.headers.get("Content-Type", "")
                if "text/html" in ctype:
                    raise RuntimeError(f"got HTML instead of data from {url} (moved/missing?)")
                expected = r.headers.get("Content-Length")
                shutil.copyfileobj(r, f)
            got = tmp.stat().st_size
            if expected is not None and got != int(expected):
                raise RuntimeError(f"truncated download: {got} of {expected} bytes")
            tmp.replace(dest)
            return got
        except Exception as e:  # noqa: BLE001
            if tmp.exists():
                tmp.unlink()
            if attempt == retries:
                raise
            print(f"  retry {attempt} for {url}: {e}", file=sys.stderr)
            time.sleep(2 * attempt)


def download_instance(name, outdir: Path, keep_gz=False, force=False):
    mps = outdir / f"{name}.mps"
    if mps.exists() and not force:
        return mps, False
    gz = outdir / f"{name}.mps.gz"
    fetch(INSTANCE_URL.format(name=name), gz)
    with gzip.open(gz, "rb") as src, open(mps.with_suffix(".mps.part"), "wb") as dst:
        shutil.copyfileobj(src, dst)
    mps.with_suffix(".mps.part").replace(mps)
    if not keep_gz:
        gz.unlink()
    return mps, True


def gzip_ok(path: Path):
    """Decompress the whole file (gzip checks every member's CRC-32 and length)."""
    try:
        with gzip.open(path, "rb") as f:
            while f.read(1 << 20):
                pass
        return True
    except (OSError, EOFError):  # gzip.BadGzipFile is an OSError
        return False


def remote_size(name):
    req = urllib.request.Request(INSTANCE_URL.format(name=name), method="HEAD",
                                 headers={"User-Agent": "milp-solver-benchmarks/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def download_gz(name, outdir: Path, expected_size=None, force=False, verify=False):
    """Fetch <name>.mps.gz and keep it compressed.  Returns (path, 'present' |
    'downloaded'); raises on a size or CRC mismatch (nothing is left behind)."""
    gz = outdir / f"{name}.mps.gz"
    if gz.exists() and not force:
        size = gz.stat().st_size
        if expected_size is not None and size != expected_size:
            print(f"  {name}: size {size} != recorded {expected_size}, re-downloading", file=sys.stderr)
        elif verify and not gzip_ok(gz):
            print(f"  {name}: corrupt gzip, re-downloading", file=sys.stderr)
        else:
            return gz, "present"
    size = fetch(INSTANCE_URL.format(name=name), gz)
    if expected_size is not None and size != expected_size:
        gz.unlink()
        raise RuntimeError(f"size {size} != recorded {expected_size} (file changed on the server? "
                           f"refresh the sizes with --solu-only --benchmark)")
    if not gzip_ok(gz):
        gz.unlink()
        raise RuntimeError("downloaded file is not a valid gzip stream (CRC/length error)")
    return gz, "downloaded"


def update_solu(names, outdir: Path, sizes=None):
    solu_path = outdir / "miplib2017.solu"
    if not solu_path.exists():
        fetch(SOLU_URL, solu_path)
    solu = parse_solu(solu_path.read_text())
    corrections = load_corrections()
    data = {"source": SOLU_URL, "instances": {}}
    if SOLU_JSON.exists():
        data = json.loads(SOLU_JSON.read_text())
        data["source"] = SOLU_URL
    for n in names:
        e = data["instances"].get(n, {})
        if n in solu:
            e.update(solu[n])
        else:
            e.update({"status": "unknown", "objective": None})
        e.pop("solu_official", None)
        e.pop("note", None)
        if n in corrections:
            # the tracked correction (benchmarks/miplib/solu_corrections.txt, e.g. binkar10_1) wins;
            # the official value stays visible as "solu_official"
            c = corrections[n]
            e["solu_official"] = e["objective"]
            e.update({"status": c["status"], "objective": c["objective"]})
            if c.get("note"):
                e["note"] = c["note"]
        if sizes and n in sizes:
            e["gz_bytes"] = sizes[n]
        data["instances"][n] = e
    data["instances"] = dict(sorted(data["instances"].items()))
    # run.py --miplib runs "subset"; the wide set is benchmarks/sets/miplib_wide.txt
    # the benchmark set is also benchmarks/sets/miplib_benchmark.txt (run.py --set miplib_benchmark)
    data["sets"] = {"subset": SUBSET, "wide": sorted(SUBSET + WIDE_EXTRA, key=str.lower),
                    "benchmark": benchmark_names(),
                    "infeasible32": set_names(INFEASIBLE32_SET)}
    SOLU_JSON.parent.mkdir(parents=True, exist_ok=True)
    SOLU_JSON.write_text(json.dumps(data, indent=1) + "\n")
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="instance names (default: SUBSET)")
    ap.add_argument("--candidates", action="store_true", help="download the whole candidate pool")
    ap.add_argument("--wide", action="store_true", help="download the wide set (SUBSET + WIDE_EXTRA)")
    ap.add_argument("--benchmark", action="store_true",
                    help="the official benchmark set (240, sets/miplib_benchmark.txt), kept as .mps.gz; "
                         "with names: only those")
    ap.add_argument("--infeasible32", action="store_true",
                    help="Mittelmann's 32 infeasible models (sets/infeasible32.txt), kept as .mps.gz; "
                         "with names: only those")
    ap.add_argument("--heldout", action="store_true",
                    help="the held-out set (sets/heldout.txt), kept as .mps.gz; with names: only those")
    ap.add_argument("--verify", action="store_true",
                    help="--benchmark, --infeasible32: also check the gzip CRC of files already present "
                         "(--heldout always checks the SHA-256)")
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--keep-gz", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-download existing files")
    ap.add_argument("--solu-only", action="store_true", help="only (re)write miplib_solu.json")
    args = ap.parse_args(argv)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    if args.heldout:
        return main_heldout(args, outdir)
    if args.benchmark:
        return main_gz_set(args, outdir, benchmark_names(), "benchmark")
    if args.infeasible32:
        return main_gz_set(args, outdir, set_names(INFEASIBLE32_SET), "infeasible32")
    default = CANDIDATES if args.candidates else (SUBSET + WIDE_EXTRA if args.wide else SUBSET)
    names = args.names or default
    if not names:
        print("no instances selected", file=sys.stderr)
        return 1
    if not args.solu_only:
        failed = []
        for i, n in enumerate(names, 1):
            try:
                path, new = download_instance(n, outdir, args.keep_gz, args.force)
                size = path.stat().st_size / 1e6
                print(f"[{i}/{len(names)}] {n}: {'downloaded' if new else 'present'} ({size:.1f} MB)",
                      flush=True)
            except Exception as e:  # noqa: BLE001
                failed.append(n)
                print(f"[{i}/{len(names)}] {n}: FAILED: {e}", file=sys.stderr, flush=True)
        if failed:
            print(f"failed: {failed}", file=sys.stderr)
    if not args.names or args.solu_only:
        update_solu(default, outdir)
        print(f"wrote {SOLU_JSON}")
    return 0


def main_heldout(args, outdir: Path):
    """--heldout: download (part of) the held-out set as .mps.gz, each file checked by size and SHA-256."""
    full = set_names(HELDOUT_SET)
    names = args.names or full
    unknown = [n for n in names if n not in full]
    if unknown:
        print(f"not in the held-out set: {unknown}", file=sys.stderr)
        return 1
    if args.solu_only:
        print("--solu-only does not apply to --heldout: reference/heldout_solu.json is part of the set",
              file=sys.stderr)
        return 1
    recorded = json.loads(HELDOUT_JSON.read_text())["instances"]
    print(f"{len(names)} instances, {sum(recorded[n]['gz_bytes'] for n in names) / 1e6:.0f} MB gzipped -> {outdir}",
          flush=True)
    failed = []
    for i, n in enumerate(names, 1):
        e, gz = recorded[n], outdir / f"{n}.mps.gz"
        try:
            st = "present"
            if args.force or not gz.exists() or sha256(gz) != e["sha256"]:
                st = "downloaded"
                fetch(e["url"], gz)
                got = (gz.stat().st_size, sha256(gz))
                if got != (e["gz_bytes"], e["sha256"]):
                    gz.unlink()
                    raise RuntimeError(f"size or SHA-256 differs from {HELDOUT_JSON.name} (file changed on the server?)")
            print(f"[{i}/{len(names)}] {n}: {st} ({e['gz_bytes'] / 1e6:.1f} MB)", flush=True)
        except Exception as ex:  # noqa: BLE001
            failed.append(n)
            print(f"[{i}/{len(names)}] {n}: FAILED: {ex}", file=sys.stderr, flush=True)
    if failed:
        print(f"failed ({len(failed)}): {' '.join(failed)}", file=sys.stderr)
        return 1
    return 0


def sha256(path: Path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def main_gz_set(args, outdir: Path, full, label):
    """--benchmark, --infeasible32: download (part of) a set as .mps.gz."""
    names = args.names or full
    unknown = [n for n in names if n not in full]
    if unknown:
        print(f"not in the {label} set: {unknown}", file=sys.stderr)
        return 1
    if args.solu_only:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(6) as ex:  # HEAD requests only
            sizes = dict(zip(full, ex.map(remote_size, full)))
        update_solu(full, outdir, sizes)
        print(f"wrote {SOLU_JSON} ({len(full)} {label} instances, "
              f"{sum(sizes.values()) / 1e6:.0f} MB gzipped in total)")
        return 0
    recorded = json.loads(SOLU_JSON.read_text())["instances"] if SOLU_JSON.exists() else {}
    total = sum(recorded.get(n, {}).get("gz_bytes", 0) for n in names)
    print(f"{len(names)} instances, {total / 1e6:.0f} MB gzipped -> {outdir}", flush=True)
    failed = []
    for i, n in enumerate(names, 1):
        try:
            path, st = download_gz(n, outdir, recorded.get(n, {}).get("gz_bytes"), args.force, args.verify)
            print(f"[{i}/{len(names)}] {n}: {st} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)
        except Exception as e:  # noqa: BLE001
            failed.append(n)
            print(f"[{i}/{len(names)}] {n}: FAILED: {e}", file=sys.stderr, flush=True)
    if failed:
        print(f"failed ({len(failed)}): {' '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
