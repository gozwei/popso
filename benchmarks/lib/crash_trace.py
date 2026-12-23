"""popso's crash report (MILP_CRASH_TRACE=1, apps/crash_trace.cpp; T-0630): find it in a run's log and resolve its
frames to function names (and file:line when the binary has line tables) with addr2line (Linux) or atos (macOS).

The report, on stderr after the solver's last output:

    popso: fatal signal 11 (SIGSEGV, code 1) at address 0x0, thread 1234
    popso: popso 0.17.5, executable /path/popso, load base 0x55d0c0a00000, named in the frames ./popso
    popso: thread stack [0x..., 0x...), 8192 KB; the fault address is not in it
    popso: backtrace, 12 frames:
    <backtrace_symbols_fd lines>
    popso: end of the crash report

backtrace_symbols_fd's lines are "path(symbol+0x1f) [0x55d0c0a1234]" or "path(+0x1234) [0x...]" with glibc (2.39
has no space before the bracket, 2.43 has one) and "3   popso   0x0000000104a1c43c symbol + 100" on macOS. Only the
frames inside the executable are resolved; the handler's own frame (on_fatal) is left out.
"""

import os
import re
import shutil
import subprocess

SIGNAL_RE = re.compile(r"^popso: fatal signal .*$", re.M)
EXE_RE = re.compile(r"^popso: popso (.*), executable (.*), load base (0x[0-9a-fA-F]+)(?:, named in the frames (.*))?$",
                    re.M)
STACK_RE = re.compile(r"^popso: thread stack .*$", re.M)
GLIBC_FRAME_RE = re.compile(r"^(.*)\((.*)\) ?\[(0x[0-9a-fA-F]+)\]$")
MAC_FRAME_RE = re.compile(r"^\d+\s+(\S+)\s+(0x[0-9a-fA-F]+) (.*)$")
END = "popso: end of the crash report"


def find_report(text):
    """The crash report in a log's text: {"signal", "stack", "version", "exe", "base", "frames": [(module, addr)],
    "before": the log before the report}, or None without one."""
    m = SIGNAL_RE.search(text)
    if not m:
        return None
    rep = {"signal": m.group(0)[len("popso: "):], "before": text[:m.start()], "stack": None, "version": None,
           "exe": None, "base": None, "name": None, "frames": []}
    body = text[m.end():]
    e = EXE_RE.search(body)
    if e:
        rep["version"], rep["exe"], rep["base"] = e.group(1), e.group(2), int(e.group(3), 16)
        rep["name"] = e.group(4)
    s = STACK_RE.search(body)
    if s:
        rep["stack"] = s.group(0)[len("popso: "):]
    for ln in body.splitlines():
        ln = ln.strip()
        if ln == END:
            break
        g = GLIBC_FRAME_RE.match(ln)
        if g:
            rep["frames"].append((g.group(1), int(g.group(3), 16)))
            continue
        mm = MAC_FRAME_RE.match(ln)
        if mm:
            rep["frames"].append((mm.group(1), int(mm.group(2), 16)))
    return rep


def _is_pie(exe):
    """True for an ELF file of type ET_DYN (position-independent: addresses are relative to the load base)."""
    try:
        with open(exe, "rb") as fh:
            head = fh.read(18)
    except OSError:
        return True
    if head[:4] != b"\x7fELF":
        return True
    return int.from_bytes(head[16:18], "little" if head[5] == 1 else "big") == 3


def resolve(rep, timeout=60):
    """The report's frames inside the executable, innermost first, as "function (file:line)" or "function" (the
    handler's own frame left out). Raises RuntimeError when they cannot be resolved (no tool, no executable)."""
    exe = rep.get("exe")
    if not exe or rep.get("base") is None:
        raise RuntimeError("the report names no executable")
    if not os.path.exists(exe):
        raise RuntimeError(f"executable {exe} not found")
    # The frames name the program as dladdr does (argv[0] with glibc: the launcher's name in the x86-64-v3 copy, the
    # link's name for a symlink), the executable line the kernel's path: a frame of either name is the executable's.
    names = {os.path.basename(exe)}
    if rep.get("name"):
        names.add(os.path.basename(rep["name"]))
    # A return address points after its call: one byte back is inside the call. The faulting frame's address is
    # exact, and one byte back would name the function before it only for a fault at a function's first byte.
    addrs = [a - 1 for mod, a in rep["frames"] if os.path.basename(mod) in names]
    if not addrs:
        if rep["frames"]:
            raise RuntimeError(f"none of the {len(rep['frames'])} frames is in {' or '.join(sorted(names))}")
        return []
    if shutil.which("atos") and not exe.endswith(".so") and _mach_o(exe):
        cmd = ["atos", "-o", exe, "-l", hex(rep["base"])] + [hex(a) for a in addrs]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if out.returncode != 0:
            raise RuntimeError(f"atos failed: {out.stderr.strip()[:200]}")
        names = [_mac_name(ln) for ln in out.stdout.splitlines() if ln.strip()]
    elif shutil.which("addr2line"):
        offs = [a - rep["base"] for a in addrs] if _is_pie(exe) else addrs
        cmd = ["addr2line", "-a", "-f", "-C", "-i", "-e", exe] + [hex(a) for a in offs]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if out.returncode != 0:
            raise RuntimeError(f"addr2line failed: {out.stderr.strip()[:200]}")
        names = _addr2line_names(out.stdout)
    else:
        raise RuntimeError("neither atos nor addr2line found")
    return [n for n in names if "crash_trace" not in n and "on_fatal" not in n]


def _mach_o(exe):
    try:
        with open(exe, "rb") as fh:
            magic = fh.read(4)
    except OSError:
        return False
    return magic in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe")


def _mac_name(line):
    """atos's "func (in popso) (file.cpp:12)" or "func (in popso) + 100" -> "func (file.cpp:12)" or "func"."""
    line = line.strip()
    m = re.match(r"^(.*?) \(in [^)]*\)(?: \((.*:\d+)\))?", line)
    if not m:
        return line
    return f"{m.group(1)} ({m.group(2)})" if m.group(2) else m.group(1)


def _addr2line_names(text):
    """addr2line -a -f -i's output: per address "0x..." then pairs of function and file:line (more pairs for inlined
    frames, innermost first) -> one entry per function, "func (file:line)" when the line is known."""
    names = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if re.match(r"^0x[0-9a-fA-F]+$", lines[i].strip()):
            i += 1
            continue
        func = lines[i].strip()
        loc = lines[i + 1].strip() if i + 1 < len(lines) else "??:0"
        i += 2
        # No line table: "??:0", "??:?", ":?" (no file either) or "file.cpp:?" (a file from the symbol table only)
        known = not loc.startswith("??") and not loc.startswith(":") and not loc.endswith((":?", ":0"))
        names.append(f"{func} ({loc})" if known else func)
    return names
