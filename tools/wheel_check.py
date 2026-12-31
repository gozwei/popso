#!/usr/bin/env python3
"""Check of an installed popso wheel: which copy of the command and of the library runs, and that the copies give
the same answers (T-0557).

    python tools/wheel_check.py [--copy auto|yes|no] [--answers] [--identity MODEL[:NODES]] ...

Run it with the Python of the environment the wheel is installed in, outside a source checkout's python/ (the
package must be the installed one; it is imported in a child process started in an empty directory). The release
workflow runs it on the Linux wheels (.github/workflows/release.yml); the Linux release check runs it before a tag,
on the x86-64 wheel. Standard library only.

The x86-64 Linux wheel is built with POPSO_X86_V3 (pyproject.toml): beside popso it has the command's x86-64-v3
copy, popso-x86-64-v3, and beside the library the library's, popso/glibc-hwcaps/x86-64-v3/libpopso.so. The v3 path
is the environment as it is, the baseline path MILP_X86_V3=0. Checked:
- the copies are in the wheel (--copy yes), are not (no), or are exactly on x86-64 Linux (auto, the default);
- on a processor that has x86-64-v3 (its /proc/cpuinfo flags), the v3 path runs both copies and the baseline path
  neither; on one without, both paths run the baseline:
  - `popso --version` ends in "(x86-64-v3)" exactly when the command's copy runs;
  - the Python package loads the library from glibc-hwcaps/x86-64-v3/ exactly then (popso._lib.path);
  - glibc's own choice for a program that loads the library by its name (glibc 2.33 or later; the package's
    directory on LD_LIBRARY_PATH): the copy on the v3 path; the baseline library when AVX2 is masked from glibc
    (GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX2), which stands in for a processor without x86-64-v3;
  - with qemu-x86_64 installed, `popso --version` on an emulated processor without x86-64-v3 (Nehalem): baseline;
- a small MILP through Python and through the command on both paths: the right answer, the same counts;
- with --answers, a small LP and a small convex QP in the same way: the known optimum, and Python's point (the wheel of
  a platform without the copies, where the two paths are the same program; T-1377);
- each --identity model solved by the command and through Python on both paths (2 threads, deterministic;
  MODEL:N stops after N nodes): the command's Status, Objective, Bound, Nodes, LP iterations and Work, and
  Python's status, objective, bound, nodes and LP iterations, equal on the two paths.
Last line "wheel-check: PASS (...)" or "wheel-check: FAIL <what> ..."; exit 1 on a failure.
"""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile

# x86-64-v3 as /proc/cpuinfo names its features (pni: SSE3, abm: LZCNT): v2 (cx16, lahf_lm, popcnt, pni, sse4_1,
# sse4_2, ssse3) and AVX, AVX2, BMI1, BMI2, F16C, FMA, LZCNT, MOVBE, XSAVE (the kernel hides the AVX ones when it
# does not save their registers). The list glibc checks before it loads from glibc-hwcaps/x86-64-v3/.
V3_FLAGS = {"cx16", "lahf_lm", "popcnt", "pni", "sse4_1", "sse4_2", "ssse3",
            "avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "abm", "movbe", "xsave"}
COPY_NOTE = "(x86-64-v3)"
HWCAPS = os.path.join("glibc-hwcaps", "x86-64-v3")
LINES = ("Status", "Objective", "Bound", "Nodes", "LP iterations", "Work")

# The release workflow's model: max 3x + 4y, x + 2y <= 14, 3x - y >= 0, x <= 10 integer; optimum 38.
SMALL_LP = """Maximize
 obj: 3 x + 4 y
Subject To
 c1: x + 2 y <= 14
 c2: 3 x - y >= 0
Bounds
 x <= 10
General
 x
End
"""

# --answers: name, the model for the command, the model for Python, the optimum, the only optimal point.
ANSWERS = (
    ("LP", """Maximize
 obj: 3 x + 5 y
Subject To
 c1: x <= 4
 c2: 2 y <= 12
 c3: 3 x + 2 y <= 18
End
""", """
m.add_constr(x <= 4); m.add_constr(2 * y <= 12); m.add_constr(3 * x + 2 * y <= 18)
m.set_objective(3 * x + 5 * y, sense=popso.MAXIMIZE)
""", 36.0, (2.0, 6.0)),
    # (x - 1)^2 + (y - 2)^2 without its constant 5: the point of x + y <= 2 nearest to (1, 2).
    ("QP", """Minimize
 obj: - 2 x - 4 y + [ 2 x ^ 2 + 2 y ^ 2 ] / 2
Subject To
 c1: x + y <= 2
End
""", """
m.add_constr(x + y <= 2)
m.set_objective(x ** 2 + y ** 2 - 2 * x - 4 * y)
""", -4.5, (0.5, 1.5)),
)

# Child processes (Python): print one JSON line.
PY_INFO = r"""
import json, os, popso, popso._lib as L
print(json.dumps({"package": os.path.dirname(os.path.abspath(popso.__file__)), "lib": L.path,
                  "version": popso.__version__}))
"""
PY_SMALL = r"""
import json, popso, popso._lib as L
m = popso.Model("t"); x = m.add_var(ub=10, vtype=popso.INTEGER); y = m.add_var()
m.add_constr(x + 2 * y <= 14); m.add_constr(3 * x - y >= 0)
m.set_objective(3 * x + 4 * y, sense=popso.MAXIMIZE)
r = m.solve(threads=2, deterministic=True)
print(json.dumps({"lib": L.path, "status": r.status, "objective": r.objective, "bound": r.bound,
                  "nodes": r.nodes, "lp_iterations": r.lp_iterations}))
"""
PY_ANSWER = r"""
import json, popso
m = popso.Model("t"); x = m.add_var(); y = m.add_var()
%s
r = m.solve(threads=2, deterministic=True, time_limit=60)
print(json.dumps({"status": r.status, "objective": r.objective, "x": [r[x], r[y]]}))
"""
PY_MODEL = r"""
import json, sys, popso, popso._lib as L
m = popso.read_mps(sys.argv[1])
params = dict(threads=2, deterministic=True, time_limit=600, mem_limit=4000)
if int(sys.argv[2]) > 0:
    params["node_limit"] = int(sys.argv[2])
r = m.solve(**params)
print(json.dumps({"lib": L.path, "status": r.status, "objective": r.objective, "bound": r.bound,
                  "nodes": r.nodes, "lp_iterations": r.lp_iterations}))
"""
PY_DLOPEN = r"""
import ctypes, json
ctypes.CDLL("libpopso.so")
with open("/proc/self/maps") as f:
    libs = sorted({l.split(None, 5)[5].strip() for l in f if l.rstrip().endswith("/libpopso.so")})
print(json.dumps({"loaded": libs}))
"""


class Check:
    def __init__(self):
        self.failed = []

    def ok(self, what, cond, detail=""):
        print("%s %s%s" % ("ok  " if cond else "FAIL", what, (": " + detail) if detail else ""))
        if not cond:
            self.failed.append(what)
        return cond


def cpu_has_v3():
    """The processor's x86-64-v3 by its /proc/cpuinfo flags (None: no such file)."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    return V3_FLAGS <= set(line.split(":", 1)[1].split())
    except OSError:
        return None
    return False


def glibc_version():
    try:
        name, ver = os.confstr("CS_GNU_LIBC_VERSION").split()
        return tuple(int(v) for v in ver.split(".")[:2]) if name == "glibc" else None
    except (AttributeError, ValueError, OSError):
        return None


def envs():
    """The two paths' environments: (name, env)."""
    base = {k: v for k, v in os.environ.items() if k not in ("POPSO_LIBRARY", "MILP_X86_V3", "PYTHONPATH")}
    return [("v3 path", dict(base)), ("baseline path", dict(base, MILP_X86_V3="0"))]


def run(cmd, env, cwd, timeout=900):
    p = subprocess.run(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def py_json(code, env, cwd, *args):
    rc, out, err = run([sys.executable, "-c", code] + list(args), env, cwd)
    lines = [l for l in out.splitlines() if l.startswith("{")]
    if rc != 0 or not lines:
        raise RuntimeError("python exited %d: %s" % (rc, (err or out).strip()[-400:]))
    return json.loads(lines[-1])


def cli_lines(out):
    got = {}
    for line in out.splitlines():
        k, sep, v = line.partition(":")
        if sep and k in LINES and k not in got:
            got[k] = v.strip()
    return got


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--copy", choices=("auto", "yes", "no"), default="auto",
                    help="the x86-64-v3 copies are in the wheel: yes, no, or auto (exactly on x86-64 Linux)")
    ap.add_argument("--answers", action="store_true",
                    help="also a small LP and a small convex QP with known answers, by the command and through Python")
    ap.add_argument("--identity", action="append", default=[], metavar="MODEL[:NODES]",
                    help="a model the two paths solve with the same counts (repeatable)")
    a = ap.parse_args()
    c = Check()
    expect_v3 = False
    tmp = tempfile.mkdtemp(prefix="wheel_check_")
    try:
        exe = ".exe" if sys.platform == "win32" else ""
        scripts = sysconfig.get_path("scripts")
        popso = os.path.join(scripts, "popso" + exe)
        if not os.path.exists(popso):
            popso = shutil.which("popso") or popso
        copy_cmd = os.path.join(os.path.dirname(popso), "popso-x86-64-v3" + exe)
        linux_x86 = sys.platform.startswith("linux") and platform.machine() in ("x86_64", "AMD64", "amd64")
        want_copy = linux_x86 if a.copy == "auto" else a.copy == "yes"
        v3cpu = cpu_has_v3() if linux_x86 else False
        glibc = glibc_version()
        print("wheel-check: python %s, %s %s, glibc %s, command %s" % (
            platform.python_version(), sys.platform, platform.machine(),
            ".".join(map(str, glibc)) if glibc else "-", popso))
        print("processor: x86-64-v3 %s" % ("yes" if v3cpu else "no" if v3cpu is False else "unknown"))
        if not c.ok("command installed", os.path.exists(popso), popso):
            raise SystemExit
        try:
            info = py_json(PY_INFO, envs()[1][1], tmp)
        except RuntimeError as e:
            c.ok("python package imports", False, str(e))
            raise SystemExit
        pkg = info["package"]
        print("package: %s (popso %s)" % (pkg, info["version"]))
        c.ok("package is the installed one, not a source checkout's",
             not os.path.exists(os.path.join(os.path.dirname(os.path.dirname(pkg)), "CMakeLists.txt")), pkg)
        lib_copy = os.path.join(pkg, HWCAPS, "libpopso.so")
        have = {"command": os.path.exists(copy_cmd), "library": os.path.exists(lib_copy)}
        for what, path in (("command", copy_cmd), ("library", lib_copy)):
            size = " (%.1f MB)" % (os.path.getsize(path) / 1e6) if have[what] else ""
            c.ok("the %s's x86-64-v3 copy %s" % (what, "is there" if want_copy else "is not there"),
                 have[what] == want_copy, path + size)
        copies = have["command"] and have["library"]
        expect_v3 = copies and bool(v3cpu)  # the copies run on the v3 path

        # Which copy runs, on each path.
        versions = {}
        for name, env in envs():
            rc, out, err = run([popso, "--version"], env, tmp)
            versions[name] = out.strip()
            runs_copy = out.strip().endswith(COPY_NOTE)
            want = expect_v3 and name == "v3 path"
            c.ok("%s: popso --version names the %s" % (name, "copy" if want else "baseline program"),
                 rc == 0 and runs_copy == want, out.strip() or err.strip())
            try:
                lib = py_json(PY_INFO, env, tmp)["lib"]
            except RuntimeError as e:
                c.ok("%s: python loads the library" % name, False, str(e))
                continue
            in_hwcaps = os.path.dirname(lib) == os.path.dirname(lib_copy)
            c.ok("%s: python loads the %s library" % (name, "copy of the" if want else "baseline"),
                 in_hwcaps == want, lib)

        # glibc's own choice by the library's name, and the AVX2 mask.
        if linux_x86 and copies:
            if glibc and glibc >= (2, 33):
                masks = [("v3 path", {}, bool(v3cpu)),
                         ("AVX2 masked from glibc", {"GLIBC_TUNABLES": "glibc.cpu.hwcaps=-AVX2"}, False)]
                for name, extra, want in masks:
                    env = dict(envs()[0][1], LD_LIBRARY_PATH=pkg, **extra)
                    try:
                        loaded = py_json(PY_DLOPEN, env, tmp)["loaded"]
                    except RuntimeError as e:
                        c.ok("glibc, %s: loads libpopso.so by name" % name, False, str(e))
                        continue
                    c.ok("glibc, %s: loads the %s by name" % (name, "copy" if want else "baseline library"),
                         len(loaded) == 1 and (os.path.dirname(loaded[0]) == os.path.dirname(lib_copy)) == want,
                         ", ".join(loaded) or "nothing")
            else:
                print("skip glibc's choice by name: glibc older than 2.33 has no glibc-hwcaps directories")
            qemu = shutil.which("qemu-x86_64")
            if qemu:
                rc, out, err = run([qemu, "-cpu", "Nehalem", popso, "--version"], envs()[0][1], tmp)
                c.ok("qemu, a processor without x86-64-v3: popso --version names the baseline program",
                     rc == 0 and not out.strip().endswith(COPY_NOTE), out.strip() or err.strip())
            else:
                print("skip qemu: qemu-x86_64 is not installed")

        # A small MILP on both paths.
        lp = os.path.join(tmp, "t.lp")
        with open(lp, "w") as f:
            f.write(SMALL_LP)
        small = {}
        for name, env in envs():
            rc, out, err = run([popso, "--threads", "2", "--deterministic", "--time-limit", "60", lp], env, tmp)
            got = cli_lines(out)
            c.ok("%s: popso solves the small MILP" % name,
                 rc == 0 and got.get("Status") == "OPTIMAL" and got.get("Objective") == "38",
                 " ".join("%s %s" % kv for kv in got.items()) or err.strip()[-300:])
            try:
                r = py_json(PY_SMALL, env, tmp)
            except RuntimeError as e:
                c.ok("%s: python solves the small MILP" % name, False, str(e))
                continue
            c.ok("%s: python solves the small MILP" % name,
                 r["status"] == "OPTIMAL" and abs(r["objective"] - 38) < 1e-6,
                 "%s %s, %d nodes" % (r["status"], r["objective"], r["nodes"]))
            small[name] = (got, {k: v for k, v in r.items() if k != "lib"})
        if len(small) == 2:
            (cli_a, py_a), (cli_b, py_b) = small.values()
            c.ok("small MILP: the same counts on both paths", cli_a == cli_b and py_a == py_b)

        # --answers: a small LP and a small QP on both paths, their objective within 1e-6 and Python's point within
        # 1e-4 (the QP's objective is flat at its optimum: a point 1e-4 away costs 1e-8).
        for tag, text, code, best, point in ANSWERS if a.answers else ():
            with open(lp, "w") as f:
                f.write(text)
            for name, env in envs():
                rc, out, err = run([popso, "--threads", "2", "--deterministic", "--time-limit", "60", lp], env, tmp)
                got = cli_lines(out)
                try:
                    value = float(got.get("Objective", "nan"))
                except ValueError:
                    value = float("nan")
                c.ok("%s: popso solves the small %s" % (name, tag),
                     rc == 0 and got.get("Status") == "OPTIMAL" and abs(value - best) < 1e-6,
                     " ".join("%s %s" % kv for kv in got.items()) or err.strip()[-300:])
                try:
                    r = py_json(PY_ANSWER % code, env, tmp)
                except RuntimeError as e:
                    c.ok("%s: python solves the small %s" % (name, tag), False, str(e))
                    continue
                c.ok("%s: python solves the small %s" % (name, tag),
                     r["status"] == "OPTIMAL" and abs(r["objective"] - best) < 1e-6
                     and all(abs(v - w) < 1e-4 for v, w in zip(r["x"], point)),
                     "%s %s at %s" % (r["status"], r["objective"], r["x"]))

        # The identity models: the same counts on both paths, by the command and through Python.
        for spec in a.identity:
            m = re.match(r"^(.*?)(?::(\d+))?$", spec)
            model, nodes = m.group(1), int(m.group(2) or 0)
            tag = os.path.basename(model) + (" (%d nodes)" % nodes if nodes else "")
            if not os.path.exists(model):
                c.ok("identity %s: model file" % tag, False, "missing: " + model)
                continue
            got = {}
            for name, env in envs():
                cmd = [popso, "--threads", "2", "--deterministic", "--time-limit", "600", "--mem-limit", "4000"]
                cmd += ["--node-limit", str(nodes)] if nodes else []
                rc, out, err = run(cmd + [model], env, tmp)
                lines = cli_lines(out)
                try:
                    r = py_json(PY_MODEL, env, tmp, model, str(nodes))
                    r.pop("lib")
                except RuntimeError as e:
                    r = {"error": str(e)}
                got[name] = (rc, lines, r)
                print("     %s, %s: command %s | python %s" % (
                    tag, name, " ".join("%s %s" % kv for kv in lines.items()) or "exit %d" % rc,
                    " ".join("%s %s" % kv for kv in r.items())))
            (rc_a, cli_a, py_a), (rc_b, cli_b, py_b) = got.values()
            c.ok("identity %s: the command's counts equal on both paths" % tag,
                 rc_a == 0 and rc_b == 0 and "Work" in cli_a and cli_a == cli_b)
            c.ok("identity %s: python's counts equal on both paths" % tag, "error" not in py_a and py_a == py_b)
    except SystemExit:
        pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if c.failed:
        print("wheel-check: FAIL " + "; ".join(c.failed))
        return 1
    print("wheel-check: PASS (%s)" % ("the v3 path runs the x86-64-v3 copies, the baseline path the baseline"
                                      if expect_v3 else "both paths run the baseline"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
