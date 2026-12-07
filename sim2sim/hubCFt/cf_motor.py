"""CrazyFlow commanded per rotor: the `cf_motor` arm.

WHAT CHANGES. Every matrix CrazyFlow run flies crazyflow 0.3.2 under `Control.attitude`: the policy's four numbers become
[collective thrust, roll, pitch, yaw] SETPOINTS that crazyflow's own Mellinger attitude controller (running at 480 Hz) turns
into rotor speeds. The other stacks are commanded at rotor level. This arm rebuilds the env's crazyflow Sim under
`Control.rotor_vel` (four rotor speeds in RPM, no onboard controller in the step pipeline: crazyflow/sim/sim.py
build_control_fns returns no stage for it) and maps the policy's four numbers to four rotor THRUSTS with the v6 contract's
mode-scaled band, the map ProjectAirSim uses (projectairsim_envs/v6_actuation.v6_mode_scale) and the rotor stacks share:

    a in [-1, 1]^4 (clipped),   c = mean(a),   u_i = DC * c + DD * (a_i - c),   thrust_i = (1 + u_i) * W / 4,

W = m * |g| read off the live sim. Each thrust is turned into the rotor-speed command by inverting crazyflow's own quadratic
thrust curve (the formula of crazyflow.control.transform.motor_force2rotor_vel, the function the Mellinger path calls), so
the rotor reaches exactly that thrust once its own first-order-like rotor dynamics (params.rotor_dyn_coef, the matrix plant's)
have settled. |u_i| <= DC, so every thrust lies in [(1 - DC) W/4, (1 + DC) W/4] = [0.0214, 0.1914] N, inside the
[thrust_min 0.0214, thrust_max 0.2] N the Mellinger path clips to; nothing is clipped.

WHAT DOES NOT CHANGE. Mass, inertia, thrust and torque curves, rotor dynamics, mixer, drag, integrator (euler), 480 Hz
physics, 30 Hz control (the command is held for SIM_FREQ // CTRL_FREQ physics steps, as the attitude setpoint is), the
observation, the reward, termination, spawn and spawn jitter, episode length. The new Sim is built with the old one's
constructor arguments except `control`, and every other block of the old Sim's data (states, state derivatives, params, core, plugins) is carried over
(working data and reset default), so every leaf but the control block is the one the scenario env built. The plant files
are not touched (the deploy tree carries the matrix's 23 pinned plant files), so the contract hash is the matrix's
9f074e60cb2508ea; the interface is recorded BESIDE the hash, in `action_interface`, read off the live env.

At a uniform action (a_i = c) the per-rotor thrust (1 + DC c) W / 4 equals what the attitude path commands for a level
setpoint at collective c (base_env maps channel 0 linearly onto [(1 - DC) W, (1 + DC) W]), so the two arms' collective
channel is the same; only the lateral and yaw channels differ (setpoint tracked by Mellinger vs differential rotor thrust).
The pre-check measures that (analysis/inputs/physics/cfm/contract_cf_motor.py, M3).

The math below is numpy-only and unit-tested without crazyflow; `cf_motor_interface` imports crazyflow and jax lazily.
"""
from __future__ import annotations

import types

import numpy as np

# The v6 band, restated (projectairsim_envs/v6_actuation.py and crazyflow_envs/v6_actuation.py carry the same two numbers).
# cf_motor_interface refuses unless the crazyflow_envs.v6_actuation module the env loaded says the same.
DC = 0.7992
DD = 0.1004
CONTROL_NAME = "rotor_vel"
INTERFACE = "cf_motor: per-rotor thrust (1 + u) W/4, u = DC*mean(a) + DD*(a - mean(a)), inverted through rpm2thrust"


def mode_scale(action, dc=DC, dd=DD):
    """Normalised action (4,) -> per-rotor thrust fraction u (4,), float64. Clips to [-1, 1] first. |u| <= dc for dd <= dc."""
    a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
    if a.shape != (4,):
        raise ValueError(f"cf_motor: want 4 action numbers, got shape {a.shape}")
    c = a.mean()
    return dc * c + dd * (a - c)


def rotor_thrusts(action, weight, dc=DC, dd=DD):
    """Per-rotor thrust in newtons, float64: (1 + u_i) * weight / 4."""
    return (1.0 + mode_scale(action, dc, dd)) * float(weight) / 4.0


def thrust_to_rpm(thrust, rpm2thrust):
    """Invert thrust = c0 + c1 r + c2 r^2 for the positive root, float64. The formula of crazyflow 0.3.2
    crazyflow.control.transform.motor_force2rotor_vel. Refuses a non-real or negative root."""
    c0, c1, c2 = (float(x) for x in np.asarray(rpm2thrust, dtype=np.float64).ravel()[:3])
    f = np.asarray(thrust, dtype=np.float64)
    disc = c1 * c1 - 4.0 * c2 * (c0 - f)
    if not (c2 > 0.0) or np.any(disc < 0.0):
        raise ValueError(f"cf_motor: thrust curve {c0, c1, c2} has no real rotor speed for thrust {f}")
    r = (-c1 + np.sqrt(disc)) / (2.0 * c2)
    if np.any(r < 0.0):
        raise ValueError(f"cf_motor: negative rotor speed {r} for thrust {f}")
    return r


def rpm_to_thrust(rpm, rpm2thrust):
    c0, c1, c2 = (float(x) for x in np.asarray(rpm2thrust, dtype=np.float64).ravel()[:3])
    r = np.asarray(rpm, dtype=np.float64)
    return c0 + c1 * r + c2 * r * r


def action_to_rpm(action, weight, rpm2thrust, dc=DC, dd=DD):
    """The command the arm hands crazyflow: four rotor speeds in RPM, float32 (the sim's dtype)."""
    return thrust_to_rpm(rotor_thrusts(action, weight, dc, dd), rpm2thrust).astype(np.float32)


# --------------------------------------------------------------------------------------------- applied to a built env
_CARRY = ("states", "states_deriv", "params", "core", "plugins")   # every SimData block but `controls` (rebuilt) is carried over


def _first(x):
    return float(np.asarray(x, dtype=np.float64).ravel()[0])


def live_weight(sim):
    p = sim.data.params
    return _first(p.mass) * abs(float(np.asarray(p.gravity_vec, dtype=np.float64).ravel()[2]))


def loaded_band():
    """(DC, DD) of the crazyflow_envs.v6_actuation module this process loaded, or None."""
    import sys
    for name, mod in list(sys.modules.items()):
        if name.endswith("crazyflow_envs.v6_actuation") and hasattr(mod, "DC") and hasattr(mod, "DD"):
            return float(mod.DC), float(mod.DD)
    return None


def _jnp():
    import jax.numpy as jnp
    return jnp


def _motor_step(self, action):
    """CrazyFlowBaseEnv.step with the actuation replaced (crazyflow_envs/base_env.py, pinned sha 8068397a): the attitude
    remap and `attitude_control` become `rotor_vel_control` of the mapped rotor speeds; everything after is the same calls
    in the same order."""
    jnp = _jnp()
    action = np.clip(action, -1.0, 1.0).astype(np.float32)
    rpm = action_to_rpm(action, self._cfm_weight, self._cfm_rpm2thrust)
    self._sim.rotor_vel_control(jnp.asarray(rpm.reshape(1, 1, 4), dtype=jnp.float32))
    self._sim.step(n_steps=self._steps_per_ctrl)

    self.step_count += 1

    obs = self._compute_obs()
    reward = self._compute_reward()
    terminated = self._compute_terminated()
    truncated = self._compute_truncated()
    info = self._compute_info()

    return obs, float(reward), bool(terminated), bool(truncated), info


def _sim_kwargs(old, control):
    """The constructor arguments of a crazyflow 0.3.2 Sim, read off a built one, with `control` replaced."""
    return dict(n_worlds=old.n_worlds, n_drones=old.n_drones, drone=old.drone, dynamics=old.dynamics, control=control,
                integrator=old.integrator, freq=old.freq, device=old.device.platform,
                xml_path=getattr(old, "_xml_path", None), fused_mjx_model=getattr(old, "fused_mjx_model", False))


def cf_motor_interface(env, sim_factory=None):
    """Switch a built CrazyFlow scenario env to per-rotor thrust commands. Refuses anything but the matrix's path
    (first_principles dynamics under Control.attitude, one world, one drone, the v6 band loaded). `sim_factory(**kw)` is for
    tests; None builds crazyflow.Sim."""
    base = getattr(env, "unwrapped", env)
    old = base._sim
    if str(getattr(old, "dynamics", None)) != "first_principles":
        raise RuntimeError(f"cf_motor needs crazyflow's first_principles dynamics, this sim runs {old.dynamics!r}")
    if str(getattr(old, "control", None)) != "attitude":
        raise RuntimeError(f"cf_motor replaces the attitude interface, this sim runs control {old.control!r}")
    if (old.n_worlds, old.n_drones) != (1, 1):
        raise RuntimeError(f"cf_motor: one world and one drone, got {old.n_worlds} x {old.n_drones}")
    band = loaded_band()
    if band != (DC, DD):
        raise RuntimeError(f"cf_motor: the loaded crazyflow_envs.v6_actuation band is {band}, the map restates {(DC, DD)}")
    if sim_factory is None:
        from crazyflow import Sim as sim_factory          # noqa: N813
        from crazyflow.control import Control
        control = Control.rotor_vel
    else:
        control = CONTROL_NAME
    new = sim_factory(**_sim_kwargs(old, control))
    for attr in ("data", "default_data"):
        src, dst = getattr(old, attr), getattr(new, attr)
        setattr(new, attr, dst.replace(**{k: getattr(src, k) for k in _CARRY}))
    old.close()
    base._sim = new
    base._cfm_weight = live_weight(new)
    base._cfm_rpm2thrust = np.asarray(new.data.params.rpm2thrust, dtype=np.float64).ravel()[:3].copy()
    base.step = types.MethodType(_motor_step, base)
    base.physics_applied = {"cf_action": "motor"}
    base.cfm_record = cf_motor_record(env)
    return base.cfm_record


def cf_motor_record(env):
    """What the live env's actuation is, read off it (never off the flag)."""
    base = getattr(env, "unwrapped", env)
    sim = base._sim
    mode = getattr(getattr(sim.data, "controls", None), "mode", None)
    step = getattr(base, "step", None)
    rec = {"control": str(getattr(sim, "control", None)), "controls_mode": None if mode is None else str(mode),
           "dynamics": str(getattr(sim, "dynamics", None)),
           "motor_step": getattr(step, "__func__", None) is _motor_step,
           "steps_per_ctrl": int(getattr(base, "_steps_per_ctrl", -1)), "sim_freq": int(getattr(sim, "freq", -1))}
    if hasattr(base, "_cfm_weight"):
        hover = action_to_rpm(np.zeros(4), base._cfm_weight, base._cfm_rpm2thrust)
        rec.update(interface=INTERFACE, DC=DC, DD=DD, weight_N=float(base._cfm_weight),
                   rpm2thrust=[float(x) for x in base._cfm_rpm2thrust],
                   rpm_hover=float(hover[0]),
                   rpm_floor=float(action_to_rpm(-np.ones(4), base._cfm_weight, base._cfm_rpm2thrust)[0]),
                   rpm_ceiling=float(action_to_rpm(np.ones(4), base._cfm_weight, base._cfm_rpm2thrust)[0]),
                   band_loaded=list(loaded_band() or ()))
    return rec


def motor_applied(env):
    """True iff the live env flies the motor interface: rotor_vel control on the first_principles path, the motor step
    bound, the v6 band loaded, and the recorded weight equal to the live sim's."""
    base = getattr(env, "unwrapped", env)
    rec = cf_motor_record(env)
    return (getattr(base, "physics_applied", None) == {"cf_action": "motor"} and rec["control"] == CONTROL_NAME
            and rec["controls_mode"] == CONTROL_NAME and rec["dynamics"] == "first_principles" and rec["motor_step"]
            and rec.get("band_loaded") == [DC, DD] and abs(rec.get("weight_N", -1.0) - live_weight(base._sim)) == 0.0)
