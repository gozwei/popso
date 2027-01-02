"""Tests of importing popso.pulp_solver, the adapter for PuLP (standard library unittest, no PuLP needed).

Run from the repository root after building:  python -m unittest discover -s python/tests
What the adapter does is tested in tests/pulp, which needs PuLP: ctest and the gate do not run it, a CI job does.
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
    def test_popso_alone_does_not_import_pulp(self):
        r = python("import sys, popso; assert 'pulp' not in sys.modules and 'popso.pulp_solver' not in sys.modules")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_without_pulp(self):
        r = python("import sys; sys.modules['pulp'] = None; import popso; print('popso'); import popso.pulp_solver")
        self.assertEqual(r.stdout.strip(), "popso")
        self.assertIn("ImportError: popso.pulp_solver needs PuLP 4 or later: pip install 'pulp>=4'", r.stderr)

    def test_old_pulp(self):
        r = python("import sys, types; m = types.ModuleType('pulp'); m.__version__ = '3.3.0'; "
                   "sys.modules['pulp'] = m; import popso.pulp_solver")
        self.assertIn("needs PuLP 4 or later, and this is PuLP 3.3.0", r.stderr)


if __name__ == "__main__":
    unittest.main()
