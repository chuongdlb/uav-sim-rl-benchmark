"""Command interfaces of the IsaacLab column: the matrix's own, per-rotor (arm R) and IsaacLab's shipped wrench (arm N).

The matrix row trains IsaacLab PPO on a body-moment interface: `a = [collective, mx, my, mz]`, `uav_envs.v6_actuation.v6_wrench` maps it to a body wrench
(thrust = W (1 + DC a0), moments = per-axis scale x a[1:4]) and the env's `_apply_action` filters the wrench with a first-order lag (tau 0.0649 s at 240 Hz) before
`set_external_force_and_torque`. This module changes ONLY the command -> target-wrench map, by replacing the name `v6_wrench` in the module of each env class that calls it
(`install`), before the environment is built. The env files under ~/uav_v6/uav_envs are not edited, and with `--interface moment` (the default) `install` is never called, so the default
path is the matrix's code, byte for byte.

  rotor   the action is four rotor commands a_i in [-1, 1]. u_i = DC mean(a) + DD (a_i - mean(a)) (the map of the Flightmare and ProjectAirSim v6 adapters: `v6_mode_scale`), rotor thrust
          T_i = (W/4)(1 + u_i), so equal commands give T/W = 1 + DC a in [0.2008, 1.7992] and a full differential gives the contract's alpha. The four rotors sit at the corners of an X
          (body x forward, y left, z up; lever L = ARM_REF/sqrt(2) on each axis) and spin alternately, and the mixer is
              Fz = sum T_i      tau_x = L sum y_i T_i      tau_y = -L sum x_i T_i      tau_z = KAPPA_REF sum s_i T_i
          with rotor 1 at (+, +) spin +1, rotor 2 at (-, +) spin -1, rotor 3 at (-, -) spin +1, rotor 4 at (+, -) spin -1 (the figure of the vehicle shows the X; the spin directions are not drawn, and
          the pattern is a convention a policy can learn either way). The first-order lag per rotor (tau 0.0649 s at 240 Hz) is applied by the env's own wrench filter: the mixer is linear and all four rotors
          share tau, so lag-then-mix and mix-then-lag are the same map (a test proves it to 1e-12), and the hover trim (every rotor at W/4) is the env's trim (wrench (W, 0, 0, 0)).
  native  IsaacLab's own quadcopter wrench: thrust = thrust_to_weight W (a0 + 1)/2 with thrust_to_weight 1.9, moments = 0.01 a[1:4] with ONE scalar moment scale, and NO actuator lag
          (the env's filter coefficient is set to zero after construction). The reference airframe (mass and J) is kept, so only the interface mapping differs.

The functions use only indexing and arithmetic, so they run on torch tensors (the env) and on numpy arrays (the tests).
"""
import math
import sys

# the contract constants, the same values as uav_envs/v6_actuation.py (a test reads that file and compares)
DC = 0.7992
DD = 0.1004
TAU_M = 0.0649
M_REF = 0.04338
J_REF = (2.5e-5, 2.8e-5, 4.9e-5)
ARM_REF = 0.05
KAPPA_REF = 0.00593893393599368
G_REF = 9.81
LEVER = ARM_REF / math.sqrt(2.0)

# the X layout: body x forward, y left; rotor k at (X[k], Y[k]) x LEVER, spin S[k]
X = (+1.0, -1.0, -1.0, +1.0)
Y = (+1.0, +1.0, -1.0, -1.0)
S = (+1.0, -1.0, +1.0, -1.0)

# IsaacLab's quadcopter task as shipped (isaaclab_tasks/direct/quadcopter): thrust_to_weight 1.9, moment_scale 0.01, no actuator
NATIVE_THRUST_TO_WEIGHT = 1.9
NATIVE_MOMENT_SCALE = 0.01

INTERFACES = ("moment", "rotor", "native")


def rotor_thrust_fractions(actions):
    """(n, 4) rotor commands in [-1, 1] -> the four u_i (the thrust of rotor i is (W/4)(1 + u_i)); |u_i| <= DC."""
    a0, a1, a2, a3 = actions[:, 0], actions[:, 1], actions[:, 2], actions[:, 3]
    m = (a0 + a1 + a2 + a3) * 0.25
    return [DC * m + DD * (a - m) for a in (a0, a1, a2, a3)]


def rotor_wrench(actions, robot_weight, moment_scale, thrust_out, moment_out):
    """Same signature as `v6_wrench`: writes the commanded wrench of the four rotor commands (`moment_scale` is ignored: the mixer carries its own lever and kappa)."""
    u = rotor_thrust_fractions(actions)
    t = [(robot_weight * 0.25) * (1.0 + ui) for ui in u]
    thrust_out[:, 0, 2] = t[0] + t[1] + t[2] + t[3]
    moment_out[:, 0, 0] = LEVER * (Y[0] * t[0] + Y[1] * t[1] + Y[2] * t[2] + Y[3] * t[3])
    moment_out[:, 0, 1] = -LEVER * (X[0] * t[0] + X[1] * t[1] + X[2] * t[2] + X[3] * t[3])
    moment_out[:, 0, 2] = KAPPA_REF * (S[0] * t[0] + S[1] * t[1] + S[2] * t[2] + S[3] * t[3])


def native_wrench(actions, robot_weight, moment_scale, thrust_out, moment_out):
    """Same signature as `v6_wrench`: IsaacLab's shipped mapping (`moment_scale` of the env, the per-axis v6 one, is ignored: ONE scalar, 0.01)."""
    thrust_out[:, 0, 2] = NATIVE_THRUST_TO_WEIGHT * robot_weight * (actions[:, 0] + 1.0) * 0.5
    for k in range(3):
        moment_out[:, 0, k] = NATIVE_MOMENT_SCALE * actions[:, 1 + k]


WRENCH = {"rotor": rotor_wrench, "native": native_wrench}


def equivalent_moment_action(c, r, p, y):
    """The rotor commands that give exactly the wrench of the matrix command [c, r, p, y] (before the per-rotor clamp): the two interfaces are the same linear map on the unclipped set."""
    sx = X
    sy = Y
    return [c + r * sy[k] - p * sx[k] + y * S[k] for k in range(4)]


def _env_classes(env_class):
    """The classes of the MRO that define `_pre_physics_step` themselves AND whose module calls `v6_wrench`: the modules whose name the env resolves. The IsaacLab base class (`DirectRLEnv`, an abstract
    `_pre_physics_step` in isaaclab.envs) is in the MRO and has no `v6_wrench`: it is skipped, not an error (the first smoke tried to patch it)."""
    out = []
    for c in env_class.__mro__:
        if "_pre_physics_step" in vars(c) and hasattr(sys.modules.get(c.__module__), "v6_wrench"):
            out.append(c)
    return out


def install(env_class, interface, log=print):
    """Replace `v6_wrench` in every module of the env class's MRO that defines a `_pre_physics_step` and calls it. Call before the environment is built. Returns the modules patched."""
    if interface not in WRENCH:
        raise ValueError(f"interface {interface!r}: install() takes rotor or native (the default 'moment' installs nothing)")
    patched = []
    for c in _env_classes(env_class):
        mod = sys.modules[c.__module__]
        mod.v6_wrench = WRENCH[interface]
        patched.append(c.__module__)
    if not patched:
        raise RuntimeError(f"{env_class}: no class of its MRO defines _pre_physics_step in a module with v6_wrench; the interface cannot be installed")
    log(f"[interface] {interface}: v6_wrench replaced in {patched}")
    return patched


def finish(env, interface):
    """After the environment is built: arm N has no actuator lag (the env's first-order filter coefficient is zero: thrust_f = thrust at every physics step)."""
    if interface == "native":
        env._v6_lag = 0.0
    return env


def diagnostics(env, interface):
    """What goes into meta.json: the interface, its constants and the env's lag coefficient."""
    d = dict(interface=interface, interface_lag_coef=float(getattr(env, "_v6_lag", float("nan"))))
    if interface == "rotor":
        d["interface_params"] = dict(DC=DC, DD=DD, ARM_REF=ARM_REF, KAPPA_REF=KAPPA_REF, X=list(X), Y=list(Y), S=list(S), lever=LEVER)
    elif interface == "native":
        d["interface_params"] = dict(thrust_to_weight=NATIVE_THRUST_TO_WEIGHT, moment_scale=NATIVE_MOMENT_SCALE, lag="none")
    return d
