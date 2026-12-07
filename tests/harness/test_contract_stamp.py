"""Pins for the v6 provenance stamp.

The stamp exists so that a v6 payload can never be mistaken for a v5 one. Each test below pins a
property that, if it broke, would let exactly that happen silently.
"""
import hashlib
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from contract_stamp import contract_stamp, loaded_plant_modules  # noqa: E402


def _fake_plant(where, name, body="X = 1\n"):
    """Register a module whose __file__ lives under `where`, as an imported plant would."""
    f = where / f"{name.replace('.', '_')}.py"
    f.write_text(body)
    mod = types.ModuleType(name)
    mod.__file__ = str(f)
    sys.modules[name] = mod
    return mod, f


def _clear(names):
    for n in names:
        sys.modules.pop(n, None)


def test_only_modules_under_the_root_are_fingerprinted(tmp_path):
    """A plant module loaded from somewhere else is not this run's plant."""
    inside, outside = tmp_path / "in", tmp_path / "out"
    inside.mkdir()
    outside.mkdir()
    _fake_plant(inside, "envs.alpha")
    _fake_plant(outside, "envs.beta", "Y = 2\n")
    try:
        mods = loaded_plant_modules(str(inside))
        assert "envs.alpha" in mods
        assert "envs.beta" not in mods
    finally:
        _clear(["envs.alpha", "envs.beta"])


def test_hash_changes_when_a_plant_file_changes(tmp_path):
    """The whole point: edit the plant, get a different fingerprint."""
    _, f = _fake_plant(tmp_path, "envs.gamma", "BAND = 0.15\n")
    try:
        before = contract_stamp(str(tmp_path))["contract_hash"]
        f.write_text("BAND = 0.7992\n")
        after = contract_stamp(str(tmp_path))["contract_hash"]
        assert before != after
    finally:
        _clear(["envs.gamma"])


def test_protocol_is_read_from_the_plant_not_a_flag(tmp_path):
    """v6 is detected by a v6_actuation module being loaded, never by an argument."""
    _fake_plant(tmp_path, "envs.delta")
    try:
        assert contract_stamp(str(tmp_path))["protocol"] == "v5"
        mod, _ = _fake_plant(tmp_path, "envs.v6_actuation", "DC = 0.7992\nDD = 0.2008\n")
        mod.DC, mod.DD = 0.7992, 0.2008
        st = contract_stamp(str(tmp_path))
        assert st["protocol"] == "v6"
        assert st["band"] == {"DC": 0.7992, "DD": 0.2008}
    finally:
        _clear(["envs.delta", "envs.v6_actuation"])


def test_stamp_is_stable_for_an_unchanged_plant(tmp_path):
    """Two runs of the same tree must agree, or the fold's identity check is noise."""
    _fake_plant(tmp_path, "envs.epsilon")
    try:
        assert contract_stamp(str(tmp_path)) == contract_stamp(str(tmp_path))
    finally:
        _clear(["envs.epsilon"])


def test_module_digest_is_the_file_content(tmp_path):
    """Pin the digest to sha256 of the source, so a stamp can be verified from the tree alone."""
    _, f = _fake_plant(tmp_path, "envs.zeta", "K = 3\n")
    try:
        mods = loaded_plant_modules(str(tmp_path))
        assert mods["envs.zeta"] == hashlib.sha256(f.read_bytes()).hexdigest()
    finally:
        _clear(["envs.zeta"])


def test_plant_data_files_are_fingerprinted(tmp_path):
    """The URDF and yaml carry the contract as much as the Python does. Hashing only the wrappers
    let a diagnostic run with a non-harmonised tilt limit carry a hash identical to the pilot's."""
    from contract_stamp import plant_data_files
    d = tmp_path / "DRL-Drones" / "gym_pybullet_drones" / "assets"
    d.mkdir(parents=True)
    (d / "cf2x.urdf").write_text('<robot><properties kf="3.16e-10" km="7.94e-12"/></robot>')
    got = plant_data_files(str(tmp_path))
    assert "DRL-Drones/gym_pybullet_drones/assets/cf2x.urdf" in got


def test_editing_the_urdf_changes_the_hash(tmp_path):
    """A mass or inertia change must move the stamp; before this it did not."""
    _fake_plant(tmp_path, "envs.eta")
    d = tmp_path / "DRL-Drones" / "gym_pybullet_drones" / "assets"
    d.mkdir(parents=True)
    f = d / "cf2x.urdf"
    try:
        f.write_text('<robot mass="0.027"/>')
        before = contract_stamp(str(tmp_path))["contract_hash"]
        f.write_text('<robot mass="0.04338"/>')
        assert contract_stamp(str(tmp_path))["contract_hash"] != before
    finally:
        _clear(["envs.eta"])


def test_runtime_override_changes_the_hash_and_is_recorded(tmp_path):
    """An override left set turns a campaign run into a diagnostic, and nothing else would say so."""
    import os as _os
    _fake_plant(tmp_path, "envs.theta")
    try:
        base = contract_stamp(str(tmp_path))
        assert base["runtime_overrides"] == {}
        _os.environ["FM_MAX_TILT_OVERRIDE"] = "2.0"
        over = contract_stamp(str(tmp_path))
        assert over["runtime_overrides"]["FM_MAX_TILT_OVERRIDE"] == "2.0"
        assert over["contract_hash"] != base["contract_hash"]
    finally:
        _os.environ.pop("FM_MAX_TILT_OVERRIDE", None)
        _clear(["envs.theta"])
