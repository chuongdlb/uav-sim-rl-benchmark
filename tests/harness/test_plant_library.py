"""plant_library: the CrazyFlow library and airframe, and the gym-pybullet engine, recorded beside the stamp.

Each check is fed the wrong input and must FAIL (memory: verify-the-checker-looked): an edited library file,
a V5 airframe, an engine package resolved outside UAV_ROOT, an env that lacks the attributes.
"""
import base64
import hashlib
import math
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import plant_library as PL          # noqa: E402

V6 = PL.CONTRACT_AIRFRAME


def _b64(data):
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def _fake_dist(site, name="crazyflow", version="0.3.2", files=None, toml=b"[cf21B_500]\nmass = 0.04338\n"):
    """A wheel-style install under `site`: package files, and a dist-info whose RECORD hashes them."""
    files = dict(files or {f"{name}/__init__.py": b"__version__ = '0.3.2'\n", f"{name}/sim/sim.py": b"X = 1\n"})
    files[f"{name}/drones/params.toml"] = toml
    for rel, data in files.items():
        p = site / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    di = site / f"{name}-{version}.dist-info"
    di.mkdir()
    (di / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    rows = [f"{rel},sha256={_b64(data)},{len(data)}" for rel, data in files.items()]
    rows += [f"{di.name}/METADATA,sha256={_b64((di / 'METADATA').read_bytes())},1", f"{di.name}/RECORD,,"]
    (di / "RECORD").write_text("\n".join(rows) + "\n")
    return site


class _Params:
    def __init__(self, mass=0.043379999697, J=(2.5e-5, 2.8e-5, 4.9e-5), L=0.035355, g=9.81):
        self.mass = np.array([mass], np.float32)
        self.J = np.diag(J).astype(np.float32)
        self.L = np.array([L], np.float32)
        self.gravity_vec = np.array([0.0, 0.0, -g], np.float32)


def _cf_env(**kw):
    base = types.SimpleNamespace(_sim=types.SimpleNamespace(data=types.SimpleNamespace(params=_Params(**kw))))
    return types.SimpleNamespace(unwrapped=base)


def _gpb_env(M=0.04338, L=0.05, J=(2.5e-5, 2.8e-5, 4.9e-5), G=9.81, KF=3.16e-10, KM=1.8767e-12):
    base = types.SimpleNamespace(M=M, L=L, J=np.diag(J), G=G, KF=KF, KM=KM)
    return types.SimpleNamespace(unwrapped=base)


# ------------------------------------------------------------------------------------------- airframe

def test_the_v6_airframe_reads_back_clean_on_both_stacks():
    for env, sim in ((_cf_env(), "cf"), (_gpb_env(), "gpb")):
        rb = PL.airframe_readback(env, sim)
        assert PL.airframe_mismatch(rb) == {}, (sim, rb)
    assert PL.airframe_readback(_cf_env(), "cf")["kappa"] is None         # not in the attitude path
    assert math.isclose(PL.airframe_readback(_gpb_env(), "gpb")["kappa"], V6["kappa"], rel_tol=1e-4)


@pytest.mark.parametrize("sim,env,field", [
    ("gpb", _gpb_env(M=0.027, L=0.0397), "mass"),                      # the V5 Crazyflie
    ("gpb", _gpb_env(G=9.8), "gravity"),                                 # gpb shipped 9.8
    ("gpb", _gpb_env(KM=7.94e-12), "kappa"),                             # the old yaw ratio 0.02513
    ("cf", _cf_env(mass=0.033), "mass"),                                  # crazyflow 0.0.2's drone
    ("cf", _cf_env(J=(1.4e-5, 1.4e-5, 2.17e-5)), "Jxx"),
    ("cf", _cf_env(L=0.0397), "arm"),
])
def test_a_wrong_airframe_is_named(sim, env, field):
    assert field in PL.airframe_mismatch(PL.airframe_readback(env, sim))


# -------------------------------------------------------------------------------------------- library

def test_an_unedited_library_passes_its_own_RECORD(tmp_path):
    lib = PL.cf_library(path=[str(_fake_dist(tmp_path))])
    assert lib["version"] == "0.3.2" and lib["record_differ"] == 0 and lib["record_ok"] == 4
    assert lib["record_unhashed"] == 1                                    # RECORD itself
    assert lib["airframe_toml_sha256"] == hashlib.sha256(b"[cf21B_500]\nmass = 0.04338\n").hexdigest()


def test_an_edit_in_place_is_caught(tmp_path):
    site = _fake_dist(tmp_path)
    (site / "crazyflow" / "drones" / "params.toml").write_bytes(b"[cf21B_500]\nmass = 0.027\n")
    lib = PL.cf_library(path=[str(site)])
    assert lib["record_differ"] == 1 and lib["differ"] == ["EDITED crazyflow/drones/params.toml"]


def test_a_missing_or_duplicated_library_is_an_error(tmp_path):
    assert "error" in PL.dist_record_check("crazyflow", path=[str(tmp_path)])
    a, b = tmp_path / "a", tmp_path / "b"
    _fake_dist(a), _fake_dist(b)
    assert "2 installed" in PL.dist_record_check("crazyflow", path=[str(a), str(b)])["error"]


def _engine(where, root):
    pkg = where / "gym_pybullet_drones"
    (pkg / "envs").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "envs" / "BaseAviary.py").write_text("G = 9.81\n")
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k.startswith("gym_pybullet_drones")}
    for name, f in (("gym_pybullet_drones", pkg / "__init__.py"),
                    ("gym_pybullet_drones.envs.BaseAviary", pkg / "envs" / "BaseAviary.py")):
        m = types.ModuleType(name)
        m.__file__ = str(f)
        sys.modules[name] = m
    try:
        return PL.gpb_engine(str(root))
    finally:
        for k in [k for k in sys.modules if k.startswith("gym_pybullet_drones")]:
            sys.modules.pop(k)
        sys.modules.update(saved)


def test_the_gpb_engine_must_resolve_under_UAV_ROOT(tmp_path):
    v6, v5 = tmp_path / "uav_v6", tmp_path / "uav"
    good = _engine(v6 / "DRL-Drones", v6)
    assert good["under_uav_root"] and good["n_modules"] == 2 and len(good["engine_digest"]) == 16
    stale = _engine(v5 / "DRL-Drones", v6)                  # the .pth hazard: v5 engine under a v6 root
    assert not stale["under_uav_root"]
    assert "uav_v6" not in stale["package_dir"]


# ------------------------------------------------------------------------------------------ the stamp

def test_the_stamp_is_ok_only_when_library_and_airframe_both_are(tmp_path):
    site = [str(_fake_dist(tmp_path))]
    assert PL.plant_library_stamp(_cf_env(), "cf", dist_path=site)["ok"]
    bad_frame = PL.plant_library_stamp(_cf_env(mass=0.033), "cf", dist_path=site)
    assert not bad_frame["ok"] and bad_frame["library_ok"] and not bad_frame["airframe_ok"]
    (tmp_path / "crazyflow" / "sim" / "sim.py").write_bytes(b"X = 2\n")
    bad_lib = PL.plant_library_stamp(_cf_env(), "cf", dist_path=site)
    assert not bad_lib["ok"] and not bad_lib["library_ok"] and bad_lib["airframe_ok"]


def test_the_stamp_never_raises():
    rec = PL.plant_library_stamp(types.SimpleNamespace(unwrapped=object()), "cf", dist_path=["/nonexistent"])
    assert rec["ok"] is False and any(e.startswith("airframe:") for e in rec["errors"])
    rec = PL.plant_library_stamp(_gpb_env(), "fm")
    assert rec["ok"] is False and rec["errors"]
