#!/usr/bin/env python3
"""v6 Gate 3 — the actuation contract, measured on every stack through one set of rules.

    python3 v6_contract.py --sim {gpb,fm,cf,il} [--out payload.json]

WHY THIS IS NOT `harness_validation.py --tests envelope,lateral`. That harness measures a stack as it
is; this one checks a stack against a contract, and the two want different windows. Everything below
exists because a window got it wrong first:

  * **Past the actuator lag.** tau = 0.0649 s ~ 2 control steps on every stack now. A fit that starts
    at t = 0 measures the ramp. (Read Flightmare's ceiling 9% low, and its inertia 5.4x high.)
  * **Clear of the ground.** A drone at the floor command falls 0.5 m in 0.35 s and a rolling one gets
    there sooner; the world clamp then zeroes its body rates while ending nothing. (Read Flightmare's
    alpha at 18% of true, and IsaacLab's at 28%.)
  * **No reset inside the window.** A rolling drone trips the tilt limit and resets mid-window with no
    exception raised. (Read IsaacLab's alpha sign-flipped at 58%.)
  * **Near hover, or corrected for speed.** Only CrazyFlow has meaningful drag (measured 0.43-0.51 /s
    against gym-pybullet's 0.04 and zero elsewhere), so achieved acceleration is NOT a common
    currency. Where a stack exposes what its actuators delivered, read that instead.
  * **Small-signal for the lateral band.** At alpha 60 the drone has rotated 1.2 rad by the time the
    lag settles. Body torque is exactly linear in the action, so measure at a fraction and scale --
    and check the linearity rather than asserting it.
  * **The four action vectors do not mean the same thing.** gym-pybullet and Flightmare take four
    ROTOR commands, so collective is [a, a, a, a] and lateral is a sign pattern; CrazyFlow takes
    [collective, roll, pitch, yaw] SETPOINTS; IsaacLab takes [collective, mx, my, mz] body moments.
    Feeding one stack another's layout is not a small error -- [1, 0, 0, 0] on a rotor stack is a
    quarter-collective with a large differential, which tumbles the drone into the floor. Each
    backend therefore declares its own semantics, and for the rotor stacks the probe reports WHICH
    body axis a pattern actually excited rather than trusting a table: the same pattern is pitch on
    gym-pybullet and negated roll on Flightmare.

Each backend asserts its own window. A violated assertion is a FAILED gate, never a quiet number.
"""
import argparse, json, os, sys
import numpy as np

DC = 0.7992
DD = 0.1004   # HALVED 2026-09-13: alpha 121 -> ~60, CrazyFlow's measured value.
              # max|u| = DC for ANY DD <= DC (the uniform action, where the differential
              # term vanishes), so the T/W band [0.2008, 1.7992] is untouched.
TAU_M = 0.0649
G = 9.81
M_REF = 0.04338
J_REF = (2.5e-5, 2.8e-5, 4.9e-5)
ARM_REF = 0.05
KAPPA_REF = 0.00593893393599368

TOL = {"hover": 0.002, "ceiling": 0.02, "floor": 0.02, "alpha": 0.10}

# Lateral probe amplitude. The window has to outlast the actuator lag (~2 control steps) without the
# drone rotating far enough for large-angle effects to bite: at alpha 60 a 20-step window reaches
# 1.2 rad. Body torque is exactly linear in the action, so a small amplitude scaled back up is the
# same measurement with none of the contamination -- and the linearity check below is what verifies
# that rather than assuming it.
LAT_AMP = 0.02


def alpha_targets():
    w = M_REF * G
    trp = (ARM_REF / np.sqrt(2.0)) * w * DD
    tyw = KAPPA_REF * w * DD
    return (trp / J_REF[0], trp / J_REF[1], tyw / J_REF[2])


# ----------------------------------------------------------------- measurement
def fit_rate(y, dt, lo, hi):
    """Slope of y over samples [lo, hi). Caller guarantees the window is clean."""
    t = np.arange(lo, hi) * dt
    return float(np.polyfit(t, y[lo:hi], 1)[0])


class Window:
    """Records a hold and refuses to hand back a window that is not measurable."""

    def __init__(self, dt, settle, n, z_floor=0.30):
        self.dt, self.settle, self.n, self.z_floor = dt, settle, n, z_floor
        self.vz, self.w, self.z, self.resets = [], [], [], 0

    def push(self, vz, w, z, reset):
        if reset:
            self.resets += 1
        self.vz.append(vz)
        self.w.append(np.asarray(w, dtype=float))
        self.z.append(z)

    def check(self, label):
        z = np.asarray(self.z)
        assert self.resets == 0, f"{label}: env reset inside the window ({self.resets} times)"
        assert len(z) >= self.settle + 6, f"{label}: only {len(z)} samples"
        assert z[self.settle:].min() > self.z_floor, (
            f"{label}: window reaches z={z[self.settle:].min():.3f} m, into the ground clamp")
        return np.asarray(self.vz), np.stack(self.w)


# ----------------------------------------------------------------- backends
# The class each gym-pybullet scenario actually flies, mirroring ablation_train.GPB_CLASSES. Gate 3
# ran on S1 alone until 2026-09-13, which is exactly why S4-S8 could sit on the v5 action map through
# a whole pilot without the gate seeing it: the contract was verified on the only column that had
# been ported.
GPB_SCENARIOS = {
    "S1": ("WaypointHoverPPO_env", "WaypointHoverAviary"),
    "S2": ("RandomWaypointPPO_env", "RandomWaypointAviary"),
    "S3": ("Figure8PPOAviary", "Figure8Aviary"),
    "S4": ("GateRacingPPO_env", "GateRacingAviary"),
    "S5": ("ObstacleNavigationV5_env", "ObstacleNavigationV5Aviary"),
    "S6": ("ObstacleGateRacingV5_env", "ObstacleGateRacingV5Aviary"),
    "S7": ("MazeNavigation3DV5_env", "MazeNavigation3DV5Aviary"),
    "S8": ("DynamicPursuitV5_env", "DynamicPursuitV5Aviary"),
}

# TD3 flies its own classes on gym-pybullet (ablation_train.GPB_CLASSES[sc]["td3"]). Gate 3 checked only
# the PPO ones until 2026-09-16, which is how TD3 S1-S3 trained a Stage 11 wave on the v5 plant.
GPB_TD3_SCENARIOS = {
    "S1": ("WaypointHoverTD3_env", "WaypointHoverTD3Aviary"),
    "S2": ("RandomWaypointTD3_env", "RandomWaypointTD3Aviary"),
    "S3": ("Figure8TD3Aviary", "Figure8TD3AviaryV2"),
    "S4": ("GateRacingTD3_env", "GateRacingTD3Aviary"),
    "S5": ("ObstacleNavigationV5_env", "ObstacleNavigationV5TD3Aviary"),
    "S6": ("ObstacleGateRacingV5_env", "ObstacleGateRacingV5TD3Aviary"),
    "S7": ("MazeNavigation3DV5_env", "MazeNavigation3DV5TD3Aviary"),
    "S8": ("DynamicPursuitV5_env", "DynamicPursuitV5TD3Aviary"),
}

SCENARIO = "S1"   # set from --scenario in __main__
ALGO = "ppo"      # set from --algo in __main__


def backend_gpb():
    import importlib
    root = os.path.expanduser("~/uav_v6/DRL-Drones")
    sys.path.insert(0, root)
    mod_name, cls_name = (GPB_TD3_SCENARIOS if ALGO == "td3" else GPB_SCENARIOS)[SCENARIO]
    cls = getattr(importlib.import_module(f"envs.{mod_name}"), cls_name)

    # Every scenario spawns where its task says; the envelope probe needs altitude and nothing else,
    # so the spawn is overridden rather than the task. Some envs do not accept initial_xyzs.
    try:
        env = cls(initial_xyzs=np.array([[0.0, 0.0, 3.0]]), ctrl_freq=30)
    except TypeError:
        env = cls(ctrl_freq=30)
    dt = 1.0 / env.CTRL_FREQ

    def state():
        s = env._getDroneStateVector(0)
        return float(s[2]), float(s[12]), s[13:16]    # z, vz, body rates

    def reset():
        env.reset()
        # Every scenario resets the drone where its TASK wants it, and several do so AFTER BaseAviary
        # has honoured initial_xyzs -- S4 and S8 spawn near 0.5 m whatever is passed. The collective
        # probe needs fall headroom: from there, the floor command puts the drone into the ground
        # clamp inside the actuator settling window, so the number read is the lag transient and not
        # the band (S4 read 0.2057 against 0.2008 for exactly that reason, and S8's lateral probe
        # could not climb at all). Lift it after the task has had its say. This moves where the
        # measurement starts; it does not touch the plant.
        import pybullet as pb
        pb.resetBasePositionAndOrientation(env.DRONE_IDS[0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0, 1.0],
                                           physicsClientId=env.CLIENT)
        pb.resetBaseVelocity(env.DRONE_IDS[0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
                             physicsClientId=env.CLIENT)
        env._updateAndStoreKinematicInformation()

    def step(a):
        before = env.episode_steps if hasattr(env, "episode_steps") else 0
        env.step(np.asarray(a, dtype=np.float32))
        after = env.episode_steps if hasattr(env, "episode_steps") else before + 1
        z, vz, w = state()
        return vz, w, z, after <= before

    def delivered():
        # The rpm the env actually applied, after its own smoothing and clipping -- not the rpm the
        # contract asks for, so this is a read of the plant and not a restatement of the command.
        #
        # `last_clipped_action` is stored by BaseAviary.step() BEFORE the physics sub-steps run, so
        # once the v6 rotor lag moved into `_physics` that field became the command again and this
        # read stopped being a plant read: it returned the ceiling on the first control step, with
        # no lag visible at all. Prefer the filtered rotor state where the mixin is active.
        f = getattr(env, "_v6_rpm_f", None)
        rpm = np.asarray(f[0] if f is not None else env.last_clipped_action, dtype=float).reshape(-1)
        return float(env.KF * (rpm ** 2).sum()) / (env.M * G)

    import pybullet as p
    mass = p.getDynamicsInfo(env.DRONE_IDS[0], -1, physicsClientId=env.CLIENT)[0]
    J = p.getDynamicsInfo(env.DRONE_IDS[0], -1, physicsClientId=env.CLIENT)[2]
    return dict(dt=dt, mass=float(mass), J=tuple(float(x) for x in J),
                reset=reset, step=step, close=env.close, delivered=delivered,
                rate=(env.PYB_FREQ, env.CTRL_FREQ), kind="rotor", fixed_decimation=True)


def backend_fm():
    root = os.path.expanduser("~/uav_v6/flightmare")
    sys.path.insert(0, root)
    sys.path.insert(0, os.path.join(root, "flightlib/build"))
    os.environ["FLIGHTMARE_PATH"] = root
    from flightmare_gym.base_wrapper import FlightmareEnv

    env = FlightmareEnv(num_envs=1)
    dt = FlightmareEnv.SIM_DT
    obs = {"o": None}

    def reset():
        obs["o"], _ = env.reset()

    def step(a):
        o, r, term, trunc, info = env.step(np.asarray(a, dtype=np.float32))
        obs["o"] = o
        return float(o[8]), o[9:12], float(o[2]), False

    return dict(dt=dt, mass=M_REF, J=J_REF, reset=reset, step=step, close=env.close,
                delivered=None, z_floor=0.10, kind="rotor",
                # Flightmare's control period is sim_dt, but Quadrotor::run substeps internally with
                # IntegratorRK4 at dtMax = 2.5e-3, so the physics runs at 400 Hz regardless.
                rate=(400.0, 1.0 / dt))


def backend_cf():
    sys.path.insert(0, os.path.expanduser("~/uav_v6"))
    from crazyflow_envs.static_waypoint import StaticWaypointEnv

    env = StaticWaypointEnv(initial_pos=np.array([0.0, 0.0, 3.0]))
    dt = 1.0 / env.CTRL_FREQ
    p = env._sim.data.params
    mass = float(np.asarray(p.mass).ravel()[0])
    J = np.asarray(p.J).reshape(3, 3)
    c = np.asarray(p.rpm2thrust).ravel()

    def reset():
        env.reset()

    def step(a):
        env.step(np.asarray(a, dtype=np.float32))
        s = env._sim.data.states
        return (float(np.asarray(s.vel).reshape(-1)[2]),
                np.asarray(s.ang_vel).reshape(-1),
                float(np.asarray(s.pos).reshape(-1)[2]), False)

    def delivered():
        r = np.asarray(env._sim.data.states.rotor_vel).reshape(-1)
        return float(np.sum(c[0] + c[1] * r + c[2] * r ** 2)) / (mass * G)

    return dict(dt=dt, mass=mass, J=(float(J[0, 0]), float(J[1, 1]), float(J[2, 2])),
                reset=reset, step=step, close=env.close, delivered=delivered,
                rate=(env.SIM_FREQ, env.CTRL_FREQ), kind="setpoint", fixed_decimation=True)


def backend_il():
    V6 = os.path.expanduser("~/uav_v6")
    sys.meta_path = [f for f in sys.meta_path
                     if "__editable___uav_envs" not in getattr(type(f), "__module__", "")]
    sys.path.insert(0, os.path.join(V6, "uav_envs"))
    from isaaclab.app import AppLauncher
    app = AppLauncher({"headless": True, "device": "cuda:0"}).app

    import torch, gymnasium as gym
    import uav_envs.s1_waypoint  # noqa
    assert uav_envs.__file__.startswith(V6), f"WRONG TREE: {uav_envs.__file__}"
    from uav_envs.v6_actuation import _np_view
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg("Isaac-Uav-S1-Waypoint-v0", device="cuda:0", num_envs=4)
    cfg.robot.init_state.pos = (0.0, 0.0, 4.0)
    cfg.max_tilt_deg = 1.0e6          # probe only; resets are detected explicitly below
    env = gym.make("Isaac-Uav-S1-Waypoint-v0", cfg=cfg)
    u = env.unwrapped
    dt = u.cfg.sim.dt * u.cfg.decimation
    view = u._robot.root_physx_view
    m_np = _np_view(view.get_masses())
    root = int(np.argmax(m_np[0]))
    off = _np_view(u._robot.data.body_pos_w)[0] - _np_view(u._robot.data.root_pos_w)[0]
    jb = _np_view(view.get_inertias()).reshape(m_np.shape[0], -1, 9)[0]
    comp = np.array([jb[root, 0], jb[root, 4], jb[root, 8]])
    for b in range(m_np.shape[1]):
        if b == root:
            continue
        x, y, z = off[b]
        comp += m_np[0, b] * np.array([y*y + z*z, x*x + z*z, x*x + y*y])
        comp += np.array([jb[b, 0], jb[b, 4], jb[b, 8]])
    prev = {"ep": 0}

    def reset():
        env.reset()
        u.episode_length_buf[:] = 0
        prev["ep"] = 0

    def step(a):
        act = torch.zeros(4, 4, device=u.device)
        act[:, :] = torch.tensor(np.asarray(a, dtype=np.float32), device=u.device)
        env.step(act)
        ep = int(u.episode_length_buf[0])
        was_reset = ep != prev["ep"] + 1
        prev["ep"] = ep
        z = float((u._robot.data.root_pos_w - u._terrain.env_origins)[0, 2])
        return (float(u._robot.data.root_lin_vel_w[0, 2]),
                u._robot.data.root_ang_vel_b[0].detach().cpu().numpy(), z, was_reset)

    def delivered():
        # The post-lag wrench actually handed to set_external_force_and_torque.
        return float(u._thrust_f[0, 0, 2]) / u._robot_weight

    def close():
        env.close()
        app.close()

    return dict(dt=dt, mass=float(m_np[0].sum()), J=tuple(float(x) for x in comp),
                reset=reset, step=step, close=close, delivered=delivered,
                rate=(1.0 / u.cfg.sim.dt, 1.0 / dt), kind="moment", fixed_decimation=True)


def backend_pas():
    """ProjectAirSim (v1.0.1, manual-controller rotors). Needs one pre-started server: PAS_PORTS and
    PAS_LOCK_DIR in the environment, UAV_ROOT holding projectairsim_envs/.

    Mass and J are the values written into the generated robot config (airframe.py); the client
    exposes no inertia getter, so J is verified through alpha below, not read back. Spawn at 3.0 m like
    the CrazyFlow backend.

    COLLECTIVE SETTLE = 20 (pas only; pre-registered 2026-10-09 BEFORE the re-run, the auditor approval).
    pas lags the THRUST itself (first-order filter on the rotor signal, thrust linear in it), so after the
    generic 10-step settle (0.333 s = 5.1 tau) 0.59% of the step remains at the window start; regressing
    a_z on v_z then reads the residual ramp as negative drag and extrapolates it ~4 m/s back to v = 0. The
    first run (53b8efc, kept as recorded) read floor 0.2050 FAIL / ceiling 1.7946 with drag -0.009 /s.
    A thrust-level lag needs settle >= 10 tau (residual < 1e-4 of the step): 20 steps = 10.3 tau. The
    cf/gpb/il backends read delivered thrust and never take this path; fm's window starts near v = 0.
      prediction (the auditor's model of this exact path): floor 0.2011 +- 0.001, ceiling 1.7989 +- 0.001
      falsifier: the fitted drag must read |drag| <= 0.002 /s on both rows (the ballistic test shows zero
                 drag); if it stays near -0.009 the explanation is wrong -- stop.
    Tolerances are unchanged (+-2%). The lateral (alpha) rows keep the generic settle.
    z_floor = -50: collision is disabled and start-landed is false, so FastPhysics has no ground clamp to
    protect against (IsStillGrounded re-arms only through a collision). The env's own bounds are lifted
    too, so the floor window (~ -0.9 m) and the ceiling window (~ 6.9 m) never truncate. Density over the
    longer windows moves tw by ~1e-4 (floor) and ~1e-3 (ceiling, ~6.9 m), inside tolerance.
    """
    sys.path.insert(0, os.path.expanduser(os.environ.get("UAV_ROOT", "~/uav_pas")))
    from projectairsim_envs import airframe
    from projectairsim_envs.static_waypoint import StaticWaypointEnv

    env = StaticWaypointEnv(initial_pos=np.array([0.0, 0.0, 3.0]))
    env.Z_MIN, env.Z_MAX, env.XY_BOUND = -1e6, 1e6, 1e6
    dt = 1.0 / env.CTRL_FREQ

    def reset():
        env.reset()

    def step(a):
        env.step(np.asarray(a, dtype=np.float32))
        return (float(env._get_vel()[2]), env._get_ang_vel(), float(env._get_pos()[2]), False)

    return dict(dt=dt, mass=airframe.MASS, J=tuple(airframe.INERTIA), reset=reset, step=step,
                close=env.close, delivered=None, kind="rotor", declared_airframe=True,
                settle=20, z_floor=-50.0,
                rate=(float(airframe.PHYS_HZ), float(airframe.CTRL_HZ)), fixed_decimation=True,
                rate_note="declared; A3 (89d1478) measured exactly 33,333,336 ns of sim time per control "
                          "step, 8e-8 longer than 1/30 s")


BACKENDS = {"gpb": backend_gpb, "fm": backend_fm, "cf": backend_cf, "il": backend_il,
            "pas": backend_pas}


# ----------------------------------------------------------------- the gate
def log(msg):
    """Replaced in __main__ with a file-backed logger; a bare print here for library use."""
    print(msg)


def run(sim, out_path=None, report=None):
    log(f"building backend {sim}")
    b = BACKENDS[sim]()
    dt, z_floor, kind = b["dt"], b.get("z_floor", 0.30), b["kind"]
    log(f"backend ready: dt={dt} kind={kind} mass={b['mass']}")

    def collective(a0):
        # rotor stacks: all four rotors together. setpoint/moment stacks: channel 0 alone.
        return [a0] * 4 if kind == "rotor" else [a0, 0.0, 0.0, 0.0]

    def lateral_cmds():
        if kind == "rotor":
            # Mean-zero sign patterns. Which body axis each excites is MEASURED, not declared --
            # [-1,+1,+1,-1] is pitch on gym-pybullet and negated roll on Flightmare.
            return [("p1", [-1, 1, 1, -1], None),
                    ("p2", [-1, -1, 1, 1], None),
                    ("p3", [1, -1, 1, -1], None)]
        return [("x", [0, 1, 0, 0], 0), ("y", [0, 0, 1, 0], 1), ("z", [0, 0, 0, 1], 2)]

    out = {"sim": sim, "scenario": SCENARIO if sim == "gpb" else None,
           "ctrl_dt": dt, "mass": b["mass"], "J": b["J"], "checks": {}}

    def hold(action, settle, n, label, need_z=1.6):
        """Reset, climb to a workable altitude if the spawn is too low, then hold and record.

        Flightmare's spawn is fixed at 0.5 m in C++ and at the floor command the drone is on the
        ground in 10 control steps -- inside the settling window. It is lifted first. Nothing about
        the measurement changes: the stacks that need lifting have no drag, so a_z does not depend
        on the airspeed the climb leaves behind, and the settling window starts after the lift.
        """
        b["reset"]()
        vz, w, z, _ = b["step"](collective(0.0))
        if z < need_z:
            for _ in range(60):
                vz, w, z, _ = b["step"](collective(1.0))
                if z >= need_z:
                    break
            else:
                raise AssertionError(f"{label}: could not climb to {need_z} m (reached {z:.2f})")
        win = Window(dt, settle, n, z_floor)
        for _ in range(settle + n):
            vz, w, z, was_reset = b["step"](action)
            win.push(vz, w, z, was_reset)
        return win.check(label)

    # --- control rate ---------------------------------------------------
    phys, ctrl = b["rate"]
    out["checks"]["control_rate_hz"] = {"value": float(ctrl), "target": 30.0,
                                        "pass": abs(ctrl - 30.0) < 1e-6}
    out["checks"]["physics_hz"] = {
        "value": float(phys),
        "note": "" if b.get("fixed_decimation") else
                "adaptive integrator -- the control period need not be an integer multiple"}
    if b.get("rate_note"):
        out["checks"]["control_rate_hz"]["note"] = b["rate_note"]
    if b.get("fixed_decimation") and abs(phys / ctrl - round(phys / ctrl)) > 1e-9:
        out["checks"]["control_rate_hz"]["pass"] = False
        out["checks"]["control_rate_hz"]["note"] = (
            f"physics {phys} is not an integer multiple of control {ctrl}")

    # --- airframe -------------------------------------------------------
    out["checks"]["mass"] = {"value": b["mass"], "target": M_REF,
                             "pass": abs(b["mass"] - M_REF) < 1e-5}
    if b.get("declared_airframe"):
        # pas: mass and J are the values written into the generated config, not read back; J is
        # verified through alpha below. A pass key here would pass by construction (the auditor S2).
        out["checks"]["mass"] = {"value": b["mass"], "target": M_REF, "note": "declared (generated config)"}
        out["checks"]["J"] = {"value": list(b["J"]), "target": list(J_REF),
                              "note": "declared (generated config); verified through alpha"}
    else:
        out["checks"]["J"] = {"value": list(b["J"]), "target": list(J_REF),
                              "pass": all(abs(x - y) / y < 0.02 for x, y in zip(b["J"], J_REF))}

    # --- collective envelope --------------------------------------------
    for label, a0, target, key in [("hover", 0.0, 1.0, "hover"),
                                   ("ceiling", 1.0, 1 + DC, "ceiling"),
                                   ("floor", -1.0, 1 - DC, "floor")]:
        if b["delivered"] is not None:
            b["reset"]()
            for _ in range(40):
                _, _, z, _ = b["step"](collective(a0))
                if z < z_floor:
                    break
            tw = b["delivered"]()
            how = "delivered thrust, read off the rotor state"
        else:
            # Regress a_z on v_z and read the INTERCEPT. A plain slope over the hold measures the
            # band minus whatever drag the stack has at the speed it reached, and the stacks differ
            # by an order of magnitude there (CrazyFlow 0.43-0.51 /s, gym-pybullet's PyBullet
            # linearDamping, Flightmare and IsaacLab none). The intercept is the band at rest; the
            # slope is the drag rate, which is itself a disclosure item.
            # backend_pas alone sets "settle" (default 10 everywhere else): see its docstring.
            settle = b.get("settle", 10)
            vz, _ = hold(collective(a0), settle=settle, n=10, label=label)
            # SETTLED SAMPLES ONLY. Across the actuator ramp a_z rises while v_z rises, which is the
            # opposite sign to drag and cancels it: fitting the whole hold reported gym-pybullet's
            # drag as 0.008 /s where the settled part alone gives 0.28 /s.
            vz = vz[settle:]
            az = np.diff(vz) / dt
            vmid = 0.5 * (vz[1:] + vz[:-1])
            if np.ptp(vmid) < 0.05:
                drag, a_rest = 0.0, float(np.mean(az))
            else:
                k, a_rest = np.polyfit(vmid, az, 1)
                drag = float(-k)
            tw = 1.0 + a_rest / G
            how = f"a_z extrapolated to rest; drag {drag:+.3f} /s"
        log(f"  {key}: {tw:.4f} (target {target:.4f})")
        ok = abs(tw - target) <= (TOL[key] if key == "hover" else TOL[key] * target)
        out["checks"][key] = {"value": tw, "target": target, "pass": bool(ok), "method": how}

    # --- lateral band ----------------------------------------------------
    # Small-signal, then scaled. Linearity is checked, not assumed. For rotor stacks the probe
    # reports which body axis a pattern excited rather than assuming a mapping.
    log("collective done; starting lateral")
    tgt = alpha_targets()
    if kind == "setpoint":
        # A tracked attitude setpoint has no "alpha at full differential" to compare. Small-signal
        # scaling is meaningless here: by the settled window the controller is already holding the
        # angle and dw/dt is ~0. What this stack has is a PEAK transient rate on the way to the
        # setpoint, and a steady-state angle. Report both, gate neither (the PI, 2026-09-12).
        for label, cmd, k in lateral_cmds():
            b["reset"]()
            peak_a, peak_w, prev = 0.0, 0.0, 0.0
            for _ in range(30):
                _, w, z, _ = b["step"](cmd)
                a = (w[k] - prev) / dt
                prev = w[k]
                if abs(a) > abs(peak_a):
                    peak_a = a
                if abs(w[k]) > abs(peak_w):
                    peak_w = w[k]
            out["checks"][f"alpha_{label}"] = {
                "value": float(abs(peak_a)), "target": tgt[k], "axis": "xyz"[k],
                "peak_body_rate": float(abs(peak_w)),
                "note": "PEAK at the full setpoint -- tracked setpoint, disclosed not gated",
            }
    else:
        # Small-signal, then scaled. Linearity is checked, not assumed. For rotor stacks the probe
        # reports which body axis a pattern excited rather than assuming a mapping.
        for label, cmd, axis_hint in lateral_cmds():
            vals, axes = {}, {}
            for amp in (LAT_AMP, 2 * LAT_AMP):
                _, w = hold([amp * c for c in cmd], settle=10, n=10, label=f"{label}@{amp}")
                rates = [fit_rate(w[:, k], dt, 10, len(w)) for k in range(3)]
                axes[amp] = int(np.argmax(np.abs(rates)))
                vals[amp] = rates[axes[amp]] / amp
            assert axes[LAT_AMP] == axes[2 * LAT_AMP], f"{label}: axis changed with amplitude"
            axis = axes[LAT_AMP]
            lin = abs(vals[2 * LAT_AMP] / vals[LAT_AMP] - 1.0)
            val = vals[LAT_AMP]
            out["checks"][f"alpha_{label}"] = {
                "value": val, "axis": "xyz"[axis], "target": tgt[axis],
                "pass": bool(abs(abs(val) - tgt[axis]) <= TOL["alpha"] * tgt[axis]),
                "linearity_error": lin, "linear": bool(lin < 0.02),
            }

    # Report and persist BEFORE closing. On IsaacLab `close()` tears down the Kit app, which takes
    # the process with it -- the first run of this harness computed every number correctly and then
    # exited 0 with nothing written, because the dump came after.
    if report is not None:
        report(out)
    if out_path:
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2, default=float)
        log(f"wrote {out_path}")
    log("closing")
    b["close"]()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True, choices=sorted(BACKENDS))
    ap.add_argument("--scenario", default="S1", choices=sorted(GPB_SCENARIOS),
                    help="gym-pybullet only: which scenario's env class to gate (default S1)")
    ap.add_argument("--algo", default="ppo", choices=["ppo", "td3"],
                    help="gym-pybullet only: gate the PPO or the TD3 env class (they are different classes)")
    ap.add_argument("--out")
    args = ap.parse_args()
    globals()["SCENARIO"] = args.scenario
    globals()["ALGO"] = args.algo

    # IsaacSim redirects Python stdout through its own logging and returns exit 0 on an unhandled
    # exception, so on that stack a failure looks exactly like a success that printed nothing.
    # Everything -- progress and any traceback -- goes to a file as well.
    trace_path = (args.out or f"/tmp/v6_{args.sim}_{args.scenario}.json") + ".trace"
    trace = open(trace_path, "w", buffering=1)

    def _log(msg):
        trace.write(f"{msg}\n")
        print(msg)

    globals()["log"] = _log

    def report(res):
        _log(f"\n=== v6 contract - {res['sim']} ===")
        _log(f"{'check':<16}{'value':>14}{'target':>12}{'':>3}{'note':<40}")
        ok_all = True
        for k, v in res["checks"].items():
            val = v["value"] if not isinstance(v["value"], list) else \
                "(" + ", ".join(f"{x:.4g}" for x in v["value"]) + ")"
            tgt = v.get("target", "")
            if isinstance(tgt, list):
                tgt = "(" + ", ".join(f"{x:.4g}" for x in tgt) + ")"
            mark = "" if "pass" not in v else (" ok " if v["pass"] else "FAIL")
            ok_all &= v.get("pass", True)
            note = v.get("note", v.get("method", ""))
            if "linearity_error" in v:
                note = (f"linearity {v['linearity_error']*100:.2f}%"
                        + ("" if v["linear"] else "  NONLINEAR"))
            vs = val if isinstance(val, str) else f"{val:.4f}"
            ts = tgt if isinstance(tgt, str) else (f"{tgt:.4f}" if tgt != "" else "")
            _log(f"{k:<16}{vs:>14}{ts:>12}{mark:>5}  {note}")
        res["gate3_pass"] = bool(ok_all)
        _log(f"\nGATE 3 {'PASS' if ok_all else 'FAIL'} for {res['sim']}")

    try:
        res = run(args.sim, out_path=args.out, report=report)
    except BaseException:
        import traceback
        trace.write(traceback.format_exc())
        trace.close()
        print(f"FAILED -- traceback written to {trace_path}", file=sys.stderr)
        raise SystemExit(2)
    trace.close()
    sys.exit(0 if res.get("gate3_pass") else 1)
