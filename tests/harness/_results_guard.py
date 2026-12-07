"""Fail loudly if a test run changes anything under resultsV3/ (the auditor F1, 2026-10-11).

On 2026-10-11 a test run overwrote the paper's tracked course-arm files with fixture rows: a test pointed a writer at the REAL
resultsV3 path and relied on a guard firing, and the guard was disabled in the copy under test. Whoever writes such a test, the
session must not end quietly. `snapshot` records the sha256 of every file under <root>/resultsV3 (tracked or not, so an ADDED file
is seen too); `problems` compares two snapshots. The pytest fixture in conftest.py uses exactly these two functions, and
test_results_guard.py exercises them on SCRATCH copies only -- never on the real tree.
"""
import hashlib
import os


def repo_root(start):
    """Marker-based (never a parent count): the first parent with .git, or with projectairsim_envs next to training/common."""
    p = os.path.realpath(start)
    while True:
        if os.path.exists(os.path.join(p, ".git")) or (os.path.isdir(os.path.join(p, "projectairsim_envs"))
                                                       and os.path.isdir(os.path.join(p, "training", "common"))):
            return p
        up = os.path.dirname(p)
        if up == p:
            raise RuntimeError("repo root not found above " + start)
        p = up


def snapshot(root):
    """{path relative to root: sha256} for every file under <root>/resultsV3 ({} when there is no such directory)."""
    base = os.path.join(root, "resultsV3")
    out = {}
    for d, _dirs, files in os.walk(base):
        for f in files:
            p = os.path.join(d, f)
            with open(p, "rb") as fh:
                out[os.path.relpath(p, root)] = hashlib.sha256(fh.read()).hexdigest()
    return out


def problems(before, after):
    """[] when nothing changed, else one line per changed, added or removed file."""
    out = []
    for k in sorted(set(before) | set(after)):
        if k not in after:
            out.append(f"REMOVED {k}")
        elif k not in before:
            out.append(f"ADDED   {k}")
        elif before[k] != after[k]:
            out.append(f"CHANGED {k}")
    return out
