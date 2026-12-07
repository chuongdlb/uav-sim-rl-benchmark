"""Fingerprint the PLANT a run actually flew, not the flags that asked for it.

WHY THIS EXISTS. `UAV_ROOT` selects which tree of environment code gets imported, so two runs with
byte-identical command lines can fly different aircraft. Nothing in a v5 payload says which tree it
came from, and once v6 runs land beside them an unstamped wave is indistinguishable from v5 --
permanently, because the evidence is the imported source and that is gone once the process exits.

So the stamp is taken from `sys.modules` AFTER the environment is built: it records the digest of
every env module actually loaded from under the root. A stamp derived from the flags would agree
with the flags by construction and catch nothing.

This is additive. Old consumers ignore the new key; the v6 fold refuses payloads without it.
"""
from __future__ import annotations

import hashlib
import os
import sys

# Module prefixes that constitute "the plant" on each stack.
# "projectairsim_envs" (2026-10-09): process-local -- a cf/fm/gpb/il process never imports a pas
# module, so its digest set, and therefore its hash, is unchanged (test_pas_v6 pins this).
_PLANT_PREFIXES = ("envs.", "crazyflow_envs", "flightmare_gym", "uav_envs", "projectairsim_envs")

# THE PYTHON MODULES ARE NOT THE WHOLE PLANT. The contract lives as much in data files as in code:
# gym-pybullet's mass, inertia, lever and yaw ratio are in a URDF; Flightmare's sim_dt, motor_tau,
# thrust_map, kappa and inertia are in a yaml and compiled into a .so; CrazyFlow's airframe is in a
# toml. Hashing only the wrappers meant a stamp could not tell two different aircraft apart -- and
# it demonstrably could not: a diagnostic run with a non-harmonised tilt limit carried a hash
# identical to the pilot's. Extensions and filenames, relative to the root.
_PLANT_DATA = ("*.urdf", "*.yaml", "*.toml", "flightgym*.so")
_PLANT_DATA_DIRS = (
    "DRL-Drones/gym_pybullet_drones/assets",
    "flightmare/flightlib/configs",
    "flightmare/flightlib/build",
)

# Runtime knobs that change the contract without changing a file. An override left set turns a
# campaign run into a diagnostic, and nothing else in the payload would record it.
_PLANT_ENV_VARS = ("FM_MAX_TILT_OVERRIDE", "UAV_ROOT")


def _sha256_file(path: str) -> str | None:
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def loaded_plant_modules(uav_root: str | None = None) -> dict[str, str]:
    """{module name: sha256 of its source file} for every loaded env module under the root."""
    root = os.path.realpath(os.path.expanduser(
        uav_root or os.environ.get("UAV_ROOT", "~/uav")))
    out: dict[str, str] = {}
    for name, mod in list(sys.modules.items()):
        if not name.startswith(_PLANT_PREFIXES):
            continue
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        rp = os.path.realpath(f)
        if not rp.startswith(root + os.sep):
            continue
        digest = _sha256_file(rp)
        if digest:
            out[name] = digest
    return out


def plant_data_files(root: str) -> dict[str, str]:
    """{path relative to root: sha256} for the data files that carry the contract."""
    import fnmatch
    out: dict[str, str] = {}
    for sub in _PLANT_DATA_DIRS:
        d = os.path.join(root, sub)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if any(fnmatch.fnmatch(name, pat) for pat in _PLANT_DATA):
                digest = _sha256_file(os.path.join(d, name))
                if digest:
                    out[os.path.join(sub, name)] = digest
    return out


def runtime_overrides() -> dict[str, str]:
    return {k: os.environ[k] for k in _PLANT_ENV_VARS if k in os.environ}


def contract_stamp(uav_root: str | None = None) -> dict:
    """The provenance record to embed in meta.json and every eval payload.

    `protocol` is inferred from the plant itself -- a `v6_actuation` module loaded from under the
    root -- rather than from a flag, for the same reason the digests are.
    """
    root = os.path.realpath(os.path.expanduser(
        uav_root or os.environ.get("UAV_ROOT", "~/uav")))
    mods = loaded_plant_modules(root)
    protocol = "v6" if any(n.endswith("v6_actuation") for n in mods) else "v5"

    band = {}
    for name, mod in list(sys.modules.items()):
        if name.endswith("v6_actuation") and hasattr(mod, "DC"):
            band = {"DC": float(mod.DC), "DD": float(mod.DD)}
            break

    data = plant_data_files(root)
    over = runtime_overrides()

    payload = "\n".join(f"{n}={d}" for n, d in sorted(mods.items()))
    payload += "\n" + "\n".join(f"{n}={d}" for n, d in sorted(data.items()))
    payload += f"\nprotocol={protocol}\nband={sorted(band.items())}"
    payload += "\n" + "\n".join(f"{k}={v}" for k, v in sorted(over.items()) if k != "UAV_ROOT")
    return {
        "protocol": protocol,
        "uav_root": root,
        "contract_hash": hashlib.sha256(payload.encode()).hexdigest()[:16],
        "band": band,
        "modules": mods,
        "n_modules": len(mods),
        "data_files": data,
        "n_data_files": len(data),
        "runtime_overrides": over,
    }
