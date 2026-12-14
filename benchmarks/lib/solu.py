#!/usr/bin/env python3
"""Known optima of the MIPLIB instances, with the tracked corrections applied.

The official MIPLIB .solu file (benchmarks/miplib/miplib2017.solu, fetched by
benchmarks/miplib/download.py, not tracked) has a few values we know to be off.
The corrections live in one tracked file, benchmarks/miplib/solu_corrections.txt,
in the .solu format (`=opt= name value`, `=best=`, `=inf=`, ...), each entry with a
`#` comment above it saying why and since when.  Every reader of the known optima
goes through this module, so a correction reaches all of them:

  parse_solu(text)          a .solu text -> {name: {status, objective}}
  load_corrections(path)    the corrections file -> {name: {status, objective, note}}
  apply_corrections(inst)   overlays the corrections on a {name: entry} dict (in place):
                            status/objective replaced, the official value kept as
                            "solu_official", the reason as "note"
  load_solu(path)           the raw .solu file, corrected
  load_solu_json(path)      benchmarks/reference/miplib_solu.json's "instances", corrected

A correction changes the reference value only; the checks that compare a run with
it are the callers' and stay as they are.

  python3 benchmarks/lib/solu.py [name ...]   prints the corrected values (.solu format)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
CORRECTIONS = BENCH / "miplib" / "solu_corrections.txt"
SOLU_FILE = BENCH / "miplib" / "miplib2017.solu"
SOLU_JSON = BENCH / "reference" / "miplib_solu.json"

_TAGS = {"=opt=": "optimal", "=best=": "best_known", "=inf=": "infeasible",
         "=unbd=": "unbounded", "=unkn=": "unknown"}
_WITH_VALUE = ("optimal", "best_known")


def _parse_line(line):
    t = line.split()
    if len(t) < 2 or t[0] not in _TAGS:
        return None
    status = _TAGS[t[0]]
    if status in _WITH_VALUE:
        if len(t) < 3:
            raise ValueError(f"no value in .solu line: {line.strip()!r}")
        return t[1], {"status": status, "objective": float(t[2])}
    return t[1], {"status": status, "objective": None}


def parse_solu(text):
    """Parse a MIPLIB .solu file -> {name: {status, objective}}."""
    out = {}
    for line in text.splitlines():
        p = _parse_line(line)
        if p:
            out[p[0]] = p[1]
    return out


def load_corrections(path=CORRECTIONS):
    """The corrections file -> {name: {status, objective, note}}; the note is the comment
    lines right above the entry.  A missing file means no corrections."""
    path = Path(path)
    out = {}
    if not path.exists():
        return out
    comment = []
    for line in path.read_text().splitlines():
        s = line.strip()
        if s.startswith("#"):
            comment.append(s.lstrip("#").strip())
            continue
        if not s:
            comment = []
            continue
        p = _parse_line(s)
        if p is None:
            raise ValueError(f"{path}: not a .solu line: {s!r}")
        name, e = p
        e["note"] = " ".join(c for c in comment if c)
        out[name] = e
        comment = []
    return out


def apply_corrections(instances, corrections=None):
    """Overlay the corrections on {name: entry} (in place; also returned).  Only names already
    in `instances` are changed.  The entry keeps the official value as "solu_official"."""
    if corrections is None:
        corrections = load_corrections()
    for n, c in corrections.items():
        e = instances.get(n)
        if e is None:
            continue
        if "solu_official" not in e:
            e["solu_official"] = e.get("objective")
        e["status"] = c["status"]
        e["objective"] = c["objective"]
        if c.get("note"):
            e["note"] = c["note"]
    return instances


def load_solu(path=SOLU_FILE, corrections=None):
    """The raw .solu file -> {name: {status, objective}}, corrected ({} when it is missing)."""
    path = Path(path)
    if not path.exists():
        return {}
    return apply_corrections(parse_solu(path.read_text()), corrections)


def load_solu_json(path=SOLU_JSON, corrections=None):
    """miplib_solu.json's "instances", corrected ({} when it is missing)."""
    path = Path(path)
    if not path.exists():
        return {}
    return apply_corrections(json.loads(path.read_text()).get("instances", {}), corrections)


def main(argv):
    names = argv[1:]
    solu = load_solu_json()
    raw = load_solu()
    for n, e in raw.items():
        solu.setdefault(n, e)
    tag = {v: k for k, v in _TAGS.items()}
    for n in names or sorted(solu, key=str.lower):
        e = solu.get(n)
        if e is None:
            print(f"{n}: not known", file=sys.stderr)
            continue
        val = "" if e.get("objective") is None else f" {e['objective']!r}"
        fix = f"   # corrected, official {e['solu_official']!r}" if "solu_official" in e else ""
        print(f"{tag.get(e.get('status'), '=unkn=')} {n}{val}{fix}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
