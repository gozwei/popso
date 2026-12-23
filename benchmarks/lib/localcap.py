"""A shared development machine's budget of threads for local solver runs, where the checkout has one
(tools/local_cap.py, a development tool that takes effect on one machine only). Without it, nothing is held or refused."""
import contextlib
import importlib.util
from pathlib import Path

_file = Path(__file__).resolve().parents[2] / "tools" / "local_cap.py"
_cap = None
if _file.is_file():
    _spec = importlib.util.spec_from_file_location("local_cap", _file)
    _cap = importlib.util.module_from_spec(_spec)
    try:
        _spec.loader.exec_module(_cap)
    except ImportError:  # no fcntl (Windows)
        _cap = None


def hold(threads, command=""):
    """A context: holds `threads` of the budget, waiting for them first."""
    return _cap.hold(threads, command) if _cap else contextlib.nullcontext()


def keep(threads):
    """Holds `threads` of the budget from here to the end of the process."""
    if _cap:
        _cap.keep(threads)


def refuse(prog, jobs, threads, argv, queue):
    """Ends the program (exit 2) if a local run of jobs x threads is more than the machine allows; the message has the
    queue's command: `queue`, with the arguments argv without -j in place of its {}."""
    if _cap:
        _cap.refuse(prog, jobs, queue.replace("{}", _cap.without_jobs(argv)), threads)
