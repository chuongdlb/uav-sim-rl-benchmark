"""Which simulator LIBRARY flew a run, and what airframe it actually flew. Recorded BESIDE the contract stamp.

WHY THIS EXISTS. `contract_stamp` digests the env modules under UAV_ROOT and the plant data files it knows
about. Two parts of the plant fall outside it (2026-09-29 read-only audit,
analysis/inputs/probes/verify_20260929/edit_static/):
  * CrazyFlow: the airframe (cf21B_500: mass, inertia, lever, gravity) is a TOML inside the INSTALLED crazyflow
    package, in whatever venv launched the run. Six CrazyFlow venvs exist; nothing in a cf payload says which
    one flew it (the stage-9 metas record `crazyflow_version: None`).
  * gym-pybullet: the engine package `gym_pybullet_drones` (BaseAviary, the URDF parser, the assets) is
    not an `envs.*` module, so it is never digested. A stale `.pth` once resolved it to the V5 tree under a
    canonical v6 hash (memory: contract-hash-blind-to-base-package; fixed on host_A 2026-09-28).

WHAT IT RECORDS, per sim (cf and gpb; fm's .so and yaml ARE stamped data files; IsaacLab forces and reads
back its own airframe in uav_envs/v6_actuation.v6_apply_airframe):
  * `library`: for cf, the installed distribution re-hashed against the wheel's own RECORD (an edit in
    place shows as `differ`), plus the airframe TOML's sha256. For gpb, where the engine package resolved,
    whether that is under UAV_ROOT, and the sha256 of every engine module loaded.
  * `airframe`: read back off the LIVE env -- what the plant flies, wherever it came from -- and compared
    with the contract.

WHY BESIDE THE STAMP, NOT IN IT. Folding any of this into `contract_hash` would change every cf and gpb hash,
and the reported rows, the fold's hash guard and the launch preflights all match on those hashes. A separate
key leaves every existing hash valid.

It never raises: an exception is recorded under `errors`, and `ok` is then False.
"""
from __future__ import annotations

import base64
import hashlib
import importlib.metadata as _md
import math
import os
import sys

# "The contract". The arm is the PHYSICAL arm; CrazyFlow's `L` is the mixer
# lever arm/sqrt(2). kappa is the torque/thrust ratio; on CrazyFlow's attitude-setpoint path it is not in
# the plant's path at all (PROTOCOL.md residuals), so it is compared only where the plant exposes it.
CONTRACT_AIRFRAME = {"mass": 0.04338, "Jxx": 2.5e-5, "Jyy": 2.8e-5, "Jzz": 4.9e-5, "arm": 0.05,
                     "gravity": 9.81, "kappa": 0.00593893393599368}
# Relative. The contract carries 4-5 significant figures and CrazyFlow's TOML writes the lever as 0.035355
# (0.05/sqrt(2) = 0.03535534, 1e-5 off). Any real airframe change is orders of magnitude larger: the V5
# Crazyflie is m 0.027, L 0.0397.
REL_TOL = 1e-4

SIMS = ("cf", "gpb")                 # the sims this module covers; others get no key at all
CF_DIST = "crazyflow"
CF_AIRFRAME_TOML = os.path.join("crazyflow", "drones", "params.toml")


def _sha256_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def dist_record_check(name, path=None):
    """Re-hash every file of an installed distribution against its own RECORD. `path` (a list of
    directories) is for tests; None searches sys.path as an import would."""
    dists = list(_md.distributions(name=name, path=path) if path is not None
                 else _md.distributions(name=name))
    if len(dists) != 1:
        return {"name": name, "error": f"{len(dists)} installed distributions named {name!r}"}
    d = dists[0]
    ok, differ, unhashed = 0, [], 0
    for f in d.files or ():
        if f.hash is None:
            unhashed += 1
            continue
        loc = f.locate()
        try:
            data = open(loc, "rb").read()
        except OSError:
            differ.append(f"MISSING {f}")
            continue
        got = base64.urlsafe_b64encode(hashlib.new(f.hash.mode, data).digest()).rstrip(b"=").decode()
        if got == f.hash.value:
            ok += 1
        else:
            differ.append(f"EDITED {f}")
    return {"name": name, "version": d.version, "location": str(d.locate_file("")),
            "record_ok": ok, "record_differ": len(differ), "record_unhashed": unhashed,
            "differ": differ[:20]}


def cf_library(path=None):
    out = dist_record_check(CF_DIST, path=path)
    if "location" in out:
        toml = os.path.join(out["location"], CF_AIRFRAME_TOML)
        out["airframe_toml"] = toml
        out["airframe_toml_sha256"] = _sha256_file(toml) if os.path.exists(toml) else None
    loaded = sys.modules.get(CF_DIST)
    out["loaded_from"] = os.path.dirname(os.path.realpath(loaded.__file__)) if getattr(loaded, "__file__", None) else None
    return out


def gpb_engine(uav_root=None):
    """Where `gym_pybullet_drones` resolved, whether that is under UAV_ROOT, and a digest of every engine
    module loaded. Read out of sys.modules: by the time this runs the env has imported its engine."""
    root = os.path.realpath(os.path.expanduser(uav_root or os.environ.get("UAV_ROOT", "~/uav")))
    pkg = sys.modules.get("gym_pybullet_drones")
    if pkg is None or not getattr(pkg, "__file__", None):
        return {"error": "gym_pybullet_drones is not loaded"}
    pkg_dir = os.path.dirname(os.path.realpath(pkg.__file__))
    mods = {}
    for name, m in list(sys.modules.items()):
        if name == "gym_pybullet_drones" or name.startswith("gym_pybullet_drones."):
            f = getattr(m, "__file__", None)
            if f and os.path.exists(f):
                mods[name] = _sha256_file(os.path.realpath(f))
    digest = hashlib.sha256("\n".join(f"{k}={v}" for k, v in sorted(mods.items())).encode()).hexdigest()[:16]
    return {"package_dir": pkg_dir, "uav_root": root, "under_uav_root": pkg_dir.startswith(root + os.sep),
            "n_modules": len(mods), "engine_digest": digest, "modules": mods}


def airframe_readback(env, sim):
    """The airframe the LIVE env flies, in the contract's terms."""
    base = getattr(env, "unwrapped", env)
    if sim == "gpb":
        J = base.J
        return {"mass": float(base.M), "Jxx": float(J[0][0]), "Jyy": float(J[1][1]), "Jzz": float(J[2][2]),
                "arm": float(base.L), "gravity": float(base.G), "kappa": float(base.KM) / float(base.KF),
                "source": "BaseAviary (URDF-parsed M, L, J, KF, KM; G)"}
    if sim == "pas":
        # Part B3: the airframe constants come from the module
        # that generated the robot config, and the drag the server was given is read back off that generated file.
        from projectairsim_envs import airframe as _af
        rec = base.drag_record() if hasattr(base, "drag_record") else None
        return {"mass": float(_af.MASS), "Jxx": float(_af.INERTIA[0]), "Jyy": float(_af.INERTIA[1]),
                "Jzz": float(_af.INERTIA[2]), "arm": float(_af.ARM), "gravity": float(_af.G_PLANT),
                "kappa": float(_af.KAPPA),
                "drag": rec, "source": "projectairsim_envs.airframe constants + generated robot_pas_v6.jsonc"}
    if sim == "cf":
        p = base._sim.data.params

        def first(x):
            return float(_flat(x)[0])
        J = _flat(p.J)
        lever = first(p.L)
        out = {"mass": first(p.mass), "Jxx": float(J[0]), "Jyy": float(J[4]), "Jzz": float(J[8]),
               "arm": lever * math.sqrt(2.0), "lever": lever, "gravity": abs(float(_flat(p.gravity_vec)[2])),
               "kappa": None, "source": "crazyflow Sim.data.params (arm = L * sqrt(2); kappa not in the "
                                        "attitude-setpoint path)"}
        # Part B2 (physics PREREG Amendment 2): the linear drag the sim integrates, off the working data and off the
        # reset default, row-major. Not a contract field (airframe_mismatch never reads it), so no verdict moves; it
        # is what lets a payload show which drag it flew (shipped diag(-0.0215, -0.0215, -0.0236) or all zero).
        if hasattr(p, "drag_matrix"):
            sim = base._sim
            dd = getattr(getattr(sim, "default_data", None), "params", None)
            out["drag_matrix"] = _flat(p.drag_matrix)
            out["drag_matrix_default"] = _flat(dd.drag_matrix) if hasattr(dd, "drag_matrix") else None
            out["dynamics"] = str(getattr(sim, "dynamics", None))
        # The cf_motor arm: the action interface read off the live env. Added
        # ONLY on an env the hub switched to rotor commands (it carries `cfm_record`), so a base or B2 record keeps its exact
        # key set. Not a contract field (airframe_mismatch never reads it).
        if hasattr(base, "cfm_record"):
            here = os.path.dirname(os.path.abspath(__file__))
            if here not in sys.path:
                sys.path.insert(0, here)
            import cf_motor
            out["action_interface"] = cf_motor.cf_motor_record(base)
        return out
    raise ValueError(f"no airframe readback for sim {sim!r}")


def _flat(x):
    try:
        import numpy as np
        return [float(v) for v in np.asarray(x).ravel()]
    except Exception:                            # noqa: BLE001
        return [float(v) for v in x]


def airframe_mismatch(readback, contract=CONTRACT_AIRFRAME, rel_tol=REL_TOL):
    """{field: {"got", "want"}} for every contract field the readback carries and misses; None fields skip."""
    out = {}
    for k, want in contract.items():
        got = readback.get(k)
        if got is None:
            continue
        if not math.isclose(float(got), want, rel_tol=rel_tol, abs_tol=0.0):
            out[k] = {"got": float(got), "want": want}
    return out


def plant_library_stamp(env, sim, uav_root=None, dist_path=None):
    """The record to store under `plant_library` in meta.json and in every eval payload. Never raises."""
    rec = {"sim": sim, "errors": []}
    if sim not in SIMS:
        rec.update(errors=[f"no plant_library record for sim {sim!r} (covers {SIMS})"], ok=False)
        return rec
    try:
        rec["library"] = cf_library(dist_path) if sim == "cf" else gpb_engine(uav_root)
    except Exception as e:                       # noqa: BLE001 -- never lose a run over provenance
        rec["errors"].append(f"library: {type(e).__name__}: {e}")
    try:
        rec["airframe"] = airframe_readback(env, sim)
        rec["airframe_mismatch"] = airframe_mismatch(rec["airframe"])
    except Exception as e:                       # noqa: BLE001
        rec["errors"].append(f"airframe: {type(e).__name__}: {e}")
    lib = rec.get("library") or {}
    if sim == "cf":
        lib_ok = (not lib.get("error") and lib.get("record_differ") == 0 and (lib.get("record_ok") or 0) > 0)
    else:
        lib_ok = bool(lib.get("under_uav_root")) and not lib.get("error")
    rec["library_ok"] = bool(lib_ok)
    rec["airframe_ok"] = "airframe" in rec and not rec.get("airframe_mismatch")
    rec["ok"] = rec["library_ok"] and rec["airframe_ok"] and not rec["errors"]
    return rec
