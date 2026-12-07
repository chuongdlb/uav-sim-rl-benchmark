"""sim_library_version: which simulator LIBRARY a run imported (defect 13, 2026-09-14).

fm stamped `sim_library: unknown` on every run (stage 11 end audit B-F10): flightgym is a C++ extension
built from source, with no __version__ and no distribution metadata. It is now named by the sha256 of
the file the process loaded. These pin that, the versioned path it must not disturb, and a control
that a name-based stamp would fail.
"""
import hashlib
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ablation_train import sim_library_version  # noqa: E402


def _fake(monkeypatch, name, path=None, version=None):
    m = types.ModuleType(name)
    if path is not None:
        m.__file__ = str(path)
    if version is not None:
        m.__version__ = version
    monkeypatch.setitem(sys.modules, name, m)
    return m


def test_unversioned_loaded_library_is_named_by_content(tmp_path, monkeypatch):
    so = tmp_path / "flightgym.cpython-312-x86_64-linux-gnu.so"
    so.write_bytes(b"\x7fELF fake flightgym")
    _fake(monkeypatch, "flightgym", path=so)
    got = sim_library_version("fm")
    want = hashlib.sha256(so.read_bytes()).hexdigest()[:16]
    assert got == f"unversioned {so.name} sha256:{want}", got
    assert "unknown" not in got


def test_the_stamp_follows_the_bytes_not_the_name(tmp_path, monkeypatch):
    """The control a name-based stamp fails: same file name, one changed byte, a different stamp."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    (a / "flightgym.so").write_bytes(b"build one")
    (b / "flightgym.so").write_bytes(b"build two")
    _fake(monkeypatch, "flightgym", path=a / "flightgym.so")
    one = sim_library_version("fm")
    _fake(monkeypatch, "flightgym", path=b / "flightgym.so")
    two = sim_library_version("fm")
    assert one != two and one.split(":")[0] == two.split(":")[0]


def test_a_versioned_library_still_reports_its_version(monkeypatch):
    _fake(monkeypatch, "crazyflow", version="0.3.2")
    assert sim_library_version("cf") == "0.3.2"


def test_loaded_with_no_file_and_no_version_is_still_unknown(monkeypatch):
    _fake(monkeypatch, "flightgym")                 # no __file__, no __version__
    assert sim_library_version("fm") == "unknown"
