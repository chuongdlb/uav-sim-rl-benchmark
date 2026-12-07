"""The resultsV3 session guard, shown to fire. Every test here works on a SCRATCH copy and never names the real resultsV3."""
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _results_guard as G  # noqa: E402

HERE = Path(__file__).resolve().parent


def _scratch(tmp_path):
    (tmp_path / "resultsV3" / "arms" / "a").mkdir(parents=True)
    (tmp_path / "resultsV3" / "per_seed.csv").write_text("x,y\n1,2\n")
    (tmp_path / "resultsV3" / "arms" / "a" / "per_seed.csv").write_text("x,y\n3,4\n")
    return str(tmp_path)


def test_an_untouched_tree_has_no_problems(tmp_path):
    root = _scratch(tmp_path)
    assert G.problems(G.snapshot(root), G.snapshot(root)) == []


@pytest.mark.parametrize("act,want", [
    (lambda r: open(os.path.join(r, "resultsV3", "per_seed.csv"), "a").write("x"), "CHANGED resultsV3/per_seed.csv"),
    (lambda r: open(os.path.join(r, "resultsV3", "arms", "a", "per_seed.csv"), "w").write(""), "CHANGED resultsV3/arms/a/per_seed.csv"),
    (lambda r: os.remove(os.path.join(r, "resultsV3", "per_seed.csv")), "REMOVED resultsV3/per_seed.csv"),
    (lambda r: open(os.path.join(r, "resultsV3", "arms", "a", "new.csv"), "w").write("n"), "ADDED   resultsV3/arms/a/new.csv"),
    (lambda r: (os.makedirs(os.path.join(r, "resultsV3", "arms", "b")), open(os.path.join(r, "resultsV3", "arms", "b", "f"), "w").write("n")),
     "ADDED   resultsV3/arms/b/f"),
])
def test_one_byte_added_removed_or_changed_is_seen(tmp_path, act, want):
    root = _scratch(tmp_path)
    before = G.snapshot(root)
    act(root)
    assert want in G.problems(before, G.snapshot(root))


def test_a_missing_resultsV3_is_an_empty_snapshot(tmp_path):
    assert G.snapshot(str(tmp_path)) == {}


def test_the_session_fixture_fails_the_session_when_a_test_writes_into_resultsV3(tmp_path):
    """The fixture itself, in a nested pytest run over a SCRATCH repo that carries a copy of conftest.py and the helper."""
    scratch = tmp_path / "scratch"
    tests = scratch / "training" / "common" / "tests"
    tests.mkdir(parents=True)
    (scratch / "projectairsim_envs").mkdir()
    shutil.copy(HERE / "conftest.py", tests / "conftest.py")
    shutil.copy(HERE / "_results_guard.py", tests / "_results_guard.py")
    _scratch(scratch)
    (tests / "test_writer.py").write_text(textwrap.dedent('''
        import os
        def test_writes_a_byte_into_resultsV3():
            root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
            with open(os.path.join(root, "resultsV3", "per_seed.csv"), "a") as f:
                f.write("x")
    '''))
    (tests / "test_honest.py").write_text("def test_nothing():\n    assert True\n")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-m", "pytest", str(tests / "test_writer.py"), "-q", "-p", "no:cacheprovider"],
                       capture_output=True, text=True, env=env, cwd=str(scratch))
    assert r.returncode != 0 and "CHANGED resultsV3/per_seed.csv" in r.stdout + r.stderr, r.stdout[-800:]
    ok = subprocess.run([sys.executable, "-m", "pytest", str(tests / "test_honest.py"), "-q", "-p", "no:cacheprovider"],
                        capture_output=True, text=True, env=env, cwd=str(scratch))
    assert ok.returncode == 0, ok.stdout[-800:]
