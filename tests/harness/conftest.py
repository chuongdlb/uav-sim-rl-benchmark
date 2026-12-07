"""Session guard: no test may change anything under resultsV3/ (see _results_guard.py)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _results_guard as G  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _resultsV3_is_untouched():
    root = G.repo_root(os.path.dirname(os.path.abspath(__file__)))
    before = G.snapshot(root)
    yield
    bad = G.problems(before, G.snapshot(root))
    if bad:
        pytest.fail("a test run changed the paper's results under resultsV3/ -- restore with `git checkout -- resultsV3` and find the "
                    "test that wrote there:\n  " + "\n  ".join(bad), pytrace=False)
