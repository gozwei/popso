"""Tests of importing popso.cvxpy_solver, the adapter for CVXPY (standard library unittest, no CVXPY needed).

Run from the repository root after building:  python -m unittest discover -s python/tests
What the adapter does is tested in tests/cvxpy, which needs CVXPY: ctest and the gate do not run it, a CI job does.
"""

import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def python(code):
    """Run code in a Python of its own, with the package on its path."""
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python"))
    return subprocess.run([sys.executable, "-c", code], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True)


class ImportTest(unittest.TestCase):
    def test_popso_alone_imports_neither_cvxpy_nor_numpy(self):
        r = python("import sys, popso; assert not {'cvxpy', 'numpy', 'popso.cvxpy_solver'} & set(sys.modules)")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_without_cvxpy(self):
        r = python("import sys; sys.modules['cvxpy'] = None; import popso; print('popso'); import popso.cvxpy_solver")
        self.assertEqual(r.stdout.strip(), "popso")
        self.assertIn("ImportError: popso.cvxpy_solver needs CVXPY 1.7 or later: pip install 'cvxpy>=1.7'", r.stderr)

    def test_old_cvxpy(self):
        r = python("import sys, types; m = types.ModuleType('cvxpy'); m.__version__ = '1.6.7'; "
                   "sys.modules['cvxpy'] = m; import popso.cvxpy_solver")
        self.assertIn("needs CVXPY 1.7 or later, and this is CVXPY 1.6.7", r.stderr)


if __name__ == "__main__":
    unittest.main()
