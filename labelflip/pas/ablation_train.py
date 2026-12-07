#!/usr/bin/env python3
"""Controlled reward-ablation training harness (closes review Major #3).

Parameterized generalization of ablation_train_v5.py to:
  --sim {gpb,fm,cf}  --scenario {S1,S2,S4}  --algo {ppo,td3}  --seed N

Pure-wrapper reward substitution: each step we read the drone state + the active goal
externally and recompute the harmonized v5 reward. NO env-file edits — the native env's
own reward is discarded by the wrapper.

Harmonized v5 reward (start-geometry-invariant; see ablation_train_v5.py history):
  r = -0.3*d_hat + 5.0*clip(prev_d_hat - d_hat, -2, 2) - 0.3*altn - 8.0*tilt
      - 0.05*speed + 1.0 + 10[d<0.5] + 5[d<0.2] - 30[episode end & d>0.5]
  where d_hat = d/denom, altn = alt_err/denom. "Episode end" is terminated OR truncated, so the -30
  also fires on a time-limit truncation more than 0.5 m from the goal, not only on a crash.
    reward_mode="dnorm"  (default): denom = per-episode initial distance d0  (the registered v5 reward)
    reward_mode="absclip" (Control B): denom = fixed SCALE_ABS metres        (d0 sensitivity probe)
  Proximity bonuses + crash use ABSOLUTE d (physical success criterion); tilt/speed absolute.

Controls:
  --obs_canon  (Control A): wrap the env in a canonical 15-D observation
               [pos(3), vel(3), rpy(3), ang_vel(3), rel_pos(3)] so the policy sees a
               common observation across sims (gpb+cf, S1 only). Observation-only — action
               stays native (forcing a common control interface is a separate confound, out of scope).
  --reward_mode {dnorm,absclip}  (Control B): see above.
  --reward_mode course [--course_K_P --course_G --course_C --course_c_rem --course_F]: the S4/S6/S7 course reward
               arm; see the course section below HarmonizedReward.
"""
import os
import zipfile
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("LD_LIBRARY_PATH", "/usr/local/lib")
# A GPU-backed JAX (--cf_vec) would otherwise reserve ~75% of the card before torch loads and a second
# process on the same GPU fails at startup; inert for CPU JAX (JAX_PLATFORMS=cpu) and for the other sims.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import warnings; warnings.filterwarnings("ignore")
import argparse, importlib, json, sys, time
from pathlib import Path
import numpy as np
import gymnasium as gym

ROOT = os.path.expanduser(os.environ.get("UAV_ROOT", "~/uav"))
FM_S1_TARGET = np.array([4.0, 4.5, 3.0], dtype=np.float64)
SCALE_ABS = 5.0   # fixed metres for the absclip (Control B) reward normalizer

# scenario -> module/class. gpb modules are {Name}PPO_env / {Name}TD3_env; fm & cf reuse one class per scenario.
GPB_CLASSES = {
    "S1": {"ppo": ("WaypointHoverPPO_env", "WaypointHoverAviary"),
           "td3": ("WaypointHoverTD3_env", "WaypointHoverTD3Aviary")},
    "S2": {"ppo": ("RandomWaypointPPO_env", "RandomWaypointAviary"),
           "td3": ("RandomWaypointTD3_env", "RandomWaypointTD3Aviary")},
    "S4": {"ppo": ("GateRacingPPO_env", "GateRacingAviary"),
           "td3": ("GateRacingTD3_env", "GateRacingTD3Aviary")},
    "S3": {"ppo": ("Figure8PPOAviary", "Figure8Aviary"),
           "td3": ("Figure8TD3Aviary", "Figure8TD3AviaryV2")},
    # S8 uses the canonical-geometry V5 subclasses (drone spawns at arena centre,
    # planar target, obstacle r=0.3) -- see DynamicPursuitV5_env.py docstring.
    "S8": {"ppo": ("DynamicPursuitV5_env", "DynamicPursuitV5Aviary"),
           "td3": ("DynamicPursuitV5_env", "DynamicPursuitV5TD3Aviary")},
    # S5 uses the canonical-geometry V5 subclasses (goal [4,4.5,3], 10 randomized
    # cylinders) -- see ObstacleNavigationV5_env.py docstring.
    "S5": {"ppo": ("ObstacleNavigationV5_env", "ObstacleNavigationV5Aviary"),
           "td3": ("ObstacleNavigationV5_env", "ObstacleNavigationV5TD3Aviary")},
    # S6 uses the canonical-geometry V5 subclasses (S4 zigzag gates at z=0.5, 15
    # randomized cylinders r=0.3) -- see ObstacleGateRacingV5_env.py docstring.
    "S6": {"ppo": ("ObstacleGateRacingV5_env", "ObstacleGateRacingV5Aviary"),
           "td3": ("ObstacleGateRacingV5_env", "ObstacleGateRacingV5TD3Aviary")},
    # S7 uses the canonical-geometry V5 subclasses (cf checkpoint zigzag + cf fixed
    # obstacle layout, curriculum off) -- see MazeNavigation3DV5_env.py docstring.
    "S7": {"ppo": ("MazeNavigation3DV5_env", "MazeNavigation3DV5Aviary"),
           "td3": ("MazeNavigation3DV5_env", "MazeNavigation3DV5TD3Aviary")},
}
FM_CLASSES = {"S1": "StaticWaypointEnv", "S2": "RandomWaypointEnv", "S3": "Figure8Env", "S4": "GateRacingEnv",
              "S5": "ObstacleNavEnv", "S6": "ObstacleGateRacingEnv", "S7": "MazeNavigationV5Env",
              "S8": "DynamicPursuitEnv"}
CF_MODULES = {"S1": "static_waypoint", "S2": "random_waypoint", "S3": "figure8", "S4": "gate_racing",
              "S5": "obstacle_nav", "S6": "obstacle_gate_racing", "S7": "maze_navigation",
              "S8": "dynamic_pursuit"}
CF_CLASSES = {"S1": "StaticWaypointEnv", "S2": "RandomWaypointEnv", "S3": "Figure8Env", "S4": "GateRacingEnv",
              "S5": "ObstacleNavEnv", "S6": "ObstacleGateRacingEnv", "S7": "MazeNavigationV5Env",
              "S8": "DynamicPursuitEnv"}
# ProjectAirSim ("pas") mirrors crazyflow_envs one-to-one: same module + class names, same hub-facing
# attrs (TARGET_WAYPOINT, _target_waypoint, GOAL, _target_pos, gate_positions, current_target_gate,
# current_gate, CHECKPOINT_POSITIONS, current_cp, _figure8_target, _obs_positions/_obs_radii,
# step_count, CTRL_FREQ, _get_pos/_get_vel/_get_rpy/_get_ang_vel, _initial_pos) -- so the branches
# below just add "pas" alongside "cf". The env package lives at projectairsim_envs/.
PAS_MODULES = dict(CF_MODULES)
PAS_CLASSES = dict(CF_CLASSES)

# Avoid reward group (pre-registered 2026-07-06): Reach v5 + canonical clearance
# penalty of -2.0 per step while min XY surface clearance < 0.5 m. Shape and
# magnitude follow the cf/fm native near-penalty convention; clearance uses the
# infinite-cylinder XY semantics that cf/fm/il all share natively.
AVOID_SCENARIOS = {"S5", "S6", "S7"}
CLEARANCE_PENALTY = 2.0
CLEARANCE_RADIUS = 0.5


# The gym-pybullet clone is named `gym-pybullet` here and `DRL-Drones` on the training
# boxes, which were provisioned before the rename and whose result artifacts deliberately
# still record the old paths. Resolve by what EXISTS rather than by a fixed name: hard-coding
# either one makes the trainer import-fail on the other machine with a bare
# "No module named 'envs'", which reads like a missing dependency rather than a wrong path.
GPB_DIRS = ("gym-pybullet", "DRL-Drones")


def _gpb_root():
    for d in GPB_DIRS:
        if os.path.isdir(f"{ROOT}/{d}/envs"):
            return f"{ROOT}/{d}"
    raise RuntimeError(
        f"no gym-pybullet checkout under {ROOT}: tried {'/, '.join(GPB_DIRS)}/. "
        "The env classes live in <clone>/envs/.")


def make_env(sim, scenario, algo):
    if sim == "gpb":
        sys.path.insert(0, _gpb_root())
        mod, cls = GPB_CLASSES[scenario][algo]
        return getattr(importlib.import_module(f"envs.{mod}"), cls)()
    if sim == "fm":
        os.environ["FLIGHTMARE_PATH"] = f"{ROOT}/flightmare"
        sys.path.insert(0, f"{ROOT}/flightmare")
        sys.path.insert(0, f"{ROOT}/flightmare/flightlib/build")
        from flightmare_gym import scenarios as SC
        return getattr(SC, FM_CLASSES[scenario])()
    if sim == "cf":
        sys.path.insert(0, ROOT)
        m = importlib.import_module(f"crazyflow_envs.{CF_MODULES[scenario]}")
        return getattr(m, CF_CLASSES[scenario])()
    if sim == "pas":
        sys.path.insert(0, ROOT)
        m = importlib.import_module(f"projectairsim_envs.{PAS_MODULES[scenario]}")
        return getattr(m, PAS_CLASSES[scenario])()
    raise ValueError(f"unknown sim {sim}")


def active_goal(env, sim, scenario):
    """Current target position the policy should reach (next gate for S4)."""
    if scenario == "S8":
        # Dynamic pursuit: the env itself advances the moving target every step;
        # read its current position directly (no external time source needed).
        if sim == "gpb":
            return np.asarray(env.target_position, dtype=np.float64)
        if sim in ("fm", "cf", "pas"):
            return np.asarray(env._target_pos, dtype=np.float64)
        raise ValueError(f"unknown sim {sim}")
    if scenario == "S5":
        # Fixed goal; gpb V5 subclass carries it on target_position, cf/fm on GOAL.
        if sim == "gpb":
            return np.asarray(env.target_position, dtype=np.float64)
        if sim in ("fm", "cf", "pas"):
            return np.asarray(env.GOAL, dtype=np.float64)
        raise ValueError(f"unknown sim {sim}")
    if scenario == "S3":
        # Figure-8 moving reference. Formula identical across sims; only the
        # per-sim time source differs. _figure8_target(t) -> (pos, vel).
        if sim == "gpb":
            t = env.step_counter / env.PYB_FREQ
        elif sim in ("cf", "pas"):
            t = env.step_count / env.CTRL_FREQ
        elif sim == "fm":
            t = env._step_count * env.SIM_DT
        else:
            raise ValueError(f"unknown sim {sim}")
        return np.asarray(env._figure8_target(t)[0], dtype=np.float64)
    if scenario == "S4":
        # Once the drone clears the final gate the index runs one past the last
        # entry (intermittent IndexError in _measure); clamp so the target stays
        # the last gate after completion.
        if sim == "gpb":
            gates = env.gate_positions
            return np.asarray(gates[min(env.current_target_gate, len(gates) - 1)], dtype=np.float64)
        if sim == "fm":
            gates = env.GATE_POSITIONS
            return np.asarray(gates[min(env._current_gate, len(gates) - 1)], dtype=np.float64)
        if sim in ("cf", "pas"):
            gates = env.gate_positions
            return np.asarray(gates[min(env.current_target_gate, len(gates) - 1)], dtype=np.float64)
    if scenario == "S6":
        # Same active-gate pattern as S4, but the cf S6 env tracks the index on
        # `current_gate` (NOT S4's `current_target_gate`) -- verified 2026-07-08.
        if sim == "gpb":
            gates = env.gate_positions
            return np.asarray(gates[min(env.current_target_gate, len(gates) - 1)], dtype=np.float64)
        if sim == "fm":
            gates = env.GATE_POSITIONS
            return np.asarray(gates[min(env._current_gate, len(gates) - 1)], dtype=np.float64)
        if sim in ("cf", "pas"):
            gates = env.gate_positions
            return np.asarray(gates[min(env.current_gate, len(gates) - 1)], dtype=np.float64)
    if scenario == "S7":
        # Sequential-checkpoint maze: active CP, clamped after completion (S4 protocol).
        if sim == "gpb":
            cps = env.checkpoints
            return np.asarray(cps[min(env.current_cp_index, len(cps) - 1)], dtype=np.float64)
        if sim == "fm":
            cps = env.CHECKPOINTS
            return np.asarray(cps[min(env._current_checkpoint, len(cps) - 1)], dtype=np.float64)
        if sim in ("cf", "pas"):
            cps = env.CHECKPOINT_POSITIONS
            return np.asarray(cps[min(env.current_cp, len(cps) - 1)], dtype=np.float64)
    # S1 / S2: a single waypoint target
    if sim == "gpb":
        return np.asarray(env.target_waypoint, dtype=np.float64)
    if sim == "fm":
        return np.asarray(getattr(env, "_target", FM_S1_TARGET), dtype=np.float64)
    if sim in ("cf", "pas"):
        if scenario == "S1":                                   # static: class attr TARGET_WAYPOINT
            return np.asarray(env.TARGET_WAYPOINT, dtype=np.float64)
        return np.asarray(env._target_waypoint, dtype=np.float64)   # S2: instance attr
    raise ValueError(f"unknown sim {sim}")


def extract_state(env, obs, sim):
    """Return (pos[3], vel[3], roll, pitch) in metres / radians, sim-native source."""
    if sim == "gpb":
        s = np.asarray(env._getDroneStateVector(0), dtype=np.float64)
        return s[0:3], s[10:13], float(s[7]), float(s[8])      # state[7:10]=[roll,pitch,yaw]
    if sim == "fm":
        o = np.asarray(obs, dtype=np.float64).ravel()
        return o[0:3], o[6:9], float(o[5]), float(o[4])         # eigen ZYX o[3:6]=[yaw,pitch,roll]
    if sim in ("cf", "pas"):
        pos = np.asarray(env._get_pos(), dtype=np.float64).ravel()
        vel = np.asarray(env._get_vel(), dtype=np.float64).ravel()
        rpy = np.asarray(env._get_rpy(), dtype=np.float64).ravel()
        return pos[:3], vel[:3], float(rpy[0]), float(rpy[1])
    raise ValueError(f"unknown sim {sim}")


_S7_TYPE_MAP = {"tall": 0, "stump": 1, "hanging": 2}


def min_clearance(pos, env, sim, scenario=""):
    """Canonical Avoid-group clearance. S5/S6: min over obstacles of the XY distance to
    the cylinder surface (infinite-cylinder semantics -- the cf/fm/il native convention).
    S7 (mixed-height maze, pre-registered 2026-07-09): 3D distance to half-infinite
    z-band cylinders -- tall solid for all z, stump solid z<1.2, hanging solid z>2.5;
    in-band -> signed XY surface distance (reduces exactly to the S5/S6 formula for
    full-height obstacles), out-of-band -> sqrt(max(h,0)^2 + dz^2).
    Positive = clearance, negative = inside a solid."""
    if scenario == "S7":
        if sim == "gpb":
            xy = np.asarray(env._obs_xy, dtype=np.float64)
        elif sim in ("fm", "cf", "pas"):
            xy = np.asarray(env._obs_positions, dtype=np.float64)[:, :2]
        else:
            raise ValueError(f"unknown sim {sim}")
        radii = np.asarray(env._obs_radii, dtype=np.float64)
        t_raw = env._obs_types
        t = np.asarray([_S7_TYPE_MAP.get(x, x) for x in t_raw], dtype=np.int64)
        h = np.linalg.norm(xy - pos[:2], axis=1) - radii
        z = float(pos[2])
        dz = np.zeros_like(h)
        dz[t == 1] = max(z - 1.2, 0.0)
        dz[t == 2] = max(2.5 - z, 0.0)
        out = np.where(dz > 0.0, np.sqrt(np.maximum(h, 0.0) ** 2 + dz ** 2), h)
        return float(out.min())
    if sim == "gpb":
        cents = np.asarray(env.obstacle_positions, dtype=np.float64)[:, :2]
        d = np.linalg.norm(cents - pos[:2], axis=1) - float(env.OBSTACLE_RADIUS)
        return float(d.min())
    if sim in ("fm", "cf", "pas"):
        cents = np.asarray(env._obs_positions, dtype=np.float64)[:, :2]
        radii = np.asarray(env._obs_radii, dtype=np.float64)
        return float((np.linalg.norm(cents - pos[:2], axis=1) - radii).min())
    raise ValueError(f"unknown sim {sim}")


# ---------------------------------------------------------------------------------------------------
# The `course` reward arm: S4 / S6 / S7 only. (pre-registered
# 27e0704). A separate arm beside the harmonized rows; the dnorm and absclip paths below are untouched.
#
#   r = alive + shaping + gate_event + completion + tilt + speed + clearance + failure   (this order)
#   alive      +1
#   shaping    K_P * (R_prev - R_post), with R(p, k) = |p - g_k| + sum_{j=k}^{n-2} |g_{j+1} - g_j| (R = 0 once
#              k = n). Potential-based and telescoping: hovering pays 0, and a pass never lowers the potential.
#   gate_event G per increment of the env's OWN counter (the attribute completed_sequence reads)
#   completion once, at the step the counter reaches n: C (withheld on S6 if the episode-latched collision
#              flag is set) + c_rem * (T - t), repaying the alive income an early end forfeits
#   tilt, speed, clearance   unchanged from the harmonized reward (clearance on S6/S7 only)
#   failure    -F when the episode ends before the env's own horizon T without completing. Not on a
#              timeout, and not on completion
#   Episode ends (spec §1, amended after the external audit, 5ac9931): completion ENDS the episode and every
#   failure is emitted as a TERMINATION; a timeout stays a TRUNCATION. gpb and cf report tilt and
#   out-of-bounds kills as truncation, and SB3 bootstraps gamma*V(s') on a truncation, so without this a
#   truncated death would cost less than a terminated one, by stack.
# ---------------------------------------------------------------------------------------------------
COURSE_SCENARIOS = ("S4", "S6", "S7")
COURSE_DEFAULTS = {"K_P": 20.0, "G": 200.0, "C": 500.0, "c_rem": 1.0, "F": 30.0}
COURSE_TERMS = ("alive", "shaping", "gate_event", "completion", "tilt", "speed", "clearance", "failure")


def course_targets(env, sim, scenario):
    """(positions (n, 3), counter) of the course: the gates (S4/S6) or checkpoints (S7), and the env's
    OWN count of them. These are the attributes ablation_eval.completed_sequence reads, so training pays
    exactly what the evaluator scores. There is no fallback: a missing attribute raises."""
    if scenario in ("S4", "S6"):
        if sim == "gpb":
            return np.asarray(env.gate_positions, dtype=np.float64), int(env.current_target_gate)
        if sim == "fm":
            return np.asarray(env.GATE_POSITIONS, dtype=np.float64), int(env._current_gate)
        if sim in ("cf", "pas"):
            k = env.current_gate if scenario == "S6" else env.current_target_gate
            return np.asarray(env.gate_positions, dtype=np.float64), int(k)
    elif scenario == "S7":
        if sim == "gpb":
            return np.asarray(env.checkpoints, dtype=np.float64), int(env.current_cp_index)
        if sim == "fm":
            return np.asarray(env.CHECKPOINTS, dtype=np.float64), int(env._current_checkpoint)
        if sim in ("cf", "pas"):
            return np.asarray(env.CHECKPOINT_POSITIONS, dtype=np.float64), int(env.current_cp)
    raise ValueError(f"course: no sequence for sim {sim} scenario {scenario}")


def course_collided(env, sim):
    """S6 episode-latched collision flag, the env's own (reset per episode by the env). On gpb, cf and fm
    an S6 contact also ENDS the episode, so completing after a contact is only possible when the last
    gate and the contact fall on the same step."""
    if sim == "gpb":
        return bool(env.collided)
    if sim in ("cf", "pas"):
        return bool(env._collision_occurred)
    if sim == "fm":
        return bool(env._collided)
    raise ValueError(f"course: no collision latch for sim {sim}")


def course_horizon(env, sim):
    """T: the control step at which the env's OWN clock truncates, read off its constants.
    gpb: _computeTruncated tests step_counter/PYB_FREQ > EPISODE_LEN_SEC BEFORE step_counter advances
         (BaseAviary.step), so the k-th step sees (k-1)*PYB_STEPS_PER_CTRL: T = 602 / 902 / 1052.
    cf:  step_count >= _max_episode_steps (base_env._time_limit_reached).
    fm:  _step_count * SIM_DT >= EPISODE_LEN_SEC (every scenario wrapper)."""
    if sim == "gpb":
        L, f, n = env.EPISODE_LEN_SEC, env.PYB_FREQ, int(env.PYB_STEPS_PER_CTRL)
        k = max(1, int(L * f / n) - 2)
        while not ((k - 1) * n / f > L):
            k += 1
        return k
    if sim in ("cf", "pas"):
        return int(env._max_episode_steps)
    if sim == "fm":
        L, dt = env.EPISODE_LEN_SEC, env.SIM_DT
        k = max(1, int(L / dt) - 2)
        while not (k * dt >= L):
            k += 1
        return k
    raise ValueError(f"course: no horizon for sim {sim}")


def course_tail(gates):
    """tail[k] = sum_{j=k}^{n-2} |g_{j+1} - g_j|, for k = 0..n; tail[n-1] = tail[n] = 0."""
    n = len(gates)
    tail = [0.0] * (n + 1)
    for k in range(n - 2, -1, -1):
        tail[k] = float(np.linalg.norm(np.asarray(gates[k + 1]) - np.asarray(gates[k]))) + tail[k + 1]
    return tail


def course_R(pos, k, gates, tail):
    """Remaining course length in metres, in 3-D along straight lines through the remaining gates."""
    if k >= len(gates):
        return 0.0
    return float(np.linalg.norm(np.asarray(pos[:3], dtype=np.float64) - gates[k])) + tail[k]


def course_terms(R_prev, R_post, k_pre, k_post, n, t, T, tilt, speed, clr, collided, ended, p):
    """One step's course reward, term by term. Pure; the IsaacLab torch port (il_course_arm.py) mirrors it
    line for line. t is the number of steps taken INCLUDING this one; T is course_horizon; ended = the
    env's own terminated or truncated.

    A step that STARTS complete (k_pre >= n) pays exactly 0. That never happens on a CPU stack, where the
    episode ends at the completing step. IsaacLab computes _get_dones BEFORE the native _get_rewards
    advances the counter, so its course-mode completion termination lands one step later, and that step
    must not pay the completion lump a second time."""
    if k_pre >= n:
        return {name: 0.0 for name in COURSE_TERMS}
    completed_now = k_post >= n
    timeout = t >= T
    return {
        "alive": 1.0,
        "shaping": p["K_P"] * (R_prev - R_post),
        "gate_event": p["G"] * float(k_post - k_pre),
        "completion": (((0.0 if collided else p["C"]) + p["c_rem"] * float(max(T - t, 0)))
                       if completed_now else 0.0),
        "tilt": -8.0 * tilt,
        "speed": -0.05 * speed,
        "clearance": (-CLEARANCE_PENALTY if (clr is not None and clr < CLEARANCE_RADIUS) else 0.0),
        "failure": (-p["F"] if (ended and not completed_now and not timeout) else 0.0),
    }


def course_flags(ended, completed, timeout):
    """(terminated, truncated) as the course arm emits them: completion and every failure terminate, a
    timeout truncates. Pure."""
    if completed:
        return True, False
    if not ended:
        return False, False
    if timeout:
        return False, True
    return True, False


def course_sum(terms):
    """The reward, summed in COURSE_TERMS order: a decomposition that sums the same way is exact."""
    r = 0.0
    for name in COURSE_TERMS:
        r += terms[name]
    return r


def course_params_resolved(course_params):
    p = dict(COURSE_DEFAULTS)
    extra = set(course_params or {}) - set(p)
    if extra:
        raise ValueError(f"course: unknown parameters {sorted(extra)}; known {sorted(p)}")
    p.update({k: float(v) for k, v in (course_params or {}).items()})
    return p


def course_params_of_run(meta_params):
    """The course magnitudes a finished run trained with, from its meta.json course_params, and a note (or None).
    Every magnitude must be recorded, except F: metas written before F became a flag (spec §8) may lack it,
    and F was then the COURSE_DEFAULTS value, so a missing F reads as that value and the note says so. Any
    other missing magnitude raises: a default could differ from what the run trained on (K_P was 80)."""
    mp = dict(meta_params or {})
    missing = [k for k in COURSE_DEFAULTS if k not in mp]
    if [k for k in missing if k != "F"]:
        raise ValueError(f"course: the run's course_params lack {missing}; only F may be absent")
    note = None
    if "F" in missing:
        mp["F"] = COURSE_DEFAULTS["F"]
        note = f"meta.json course_params predate the F flag: F read as {COURSE_DEFAULTS['F']} (COURSE_DEFAULTS)"
    return course_params_resolved(mp), note


class CanonObs(gym.ObservationWrapper):
    """Control A: replace native obs with canonical [pos,vel,rpy,ang_vel,rel_pos] (15-D).
    Supported for gpb + cf (the Control-A pair); observation only — action stays native."""
    def __init__(self, env, sim, scenario):
        super().__init__(env)
        self.sim = sim; self.scenario = scenario
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(15,), dtype=np.float32)

    def observation(self, obs):
        base = self.unwrapped            # read state directly; wrappers proxy-block private attrs
        if self.sim == "gpb":
            s = np.asarray(base._getDroneStateVector(0), dtype=np.float64)
            pos, rpy, vel, ang = s[0:3], s[7:10], s[10:13], s[13:16]
        elif self.sim == "cf":
            pos = np.asarray(base._get_pos(), dtype=np.float64).ravel()[:3]
            vel = np.asarray(base._get_vel(), dtype=np.float64).ravel()[:3]
            rpy = np.asarray(base._get_rpy(), dtype=np.float64).ravel()[:3]
            ang = np.asarray(base._get_ang_vel(), dtype=np.float64).ravel()[:3]
        else:
            raise ValueError(f"CanonObs unsupported for sim {self.sim}")
        tgt = active_goal(base, self.sim, self.scenario)
        rel = tgt[:3] - pos
        return np.concatenate([pos, vel, rpy, ang, rel]).astype(np.float32)


class HarmonizedReward(gym.Wrapper):
    def __init__(self, env, sim, scenario, reward_mode="dnorm", course_params=None, kill_as_termination=False):
        super().__init__(env)
        self.sim = sim; self.scenario = scenario; self.reward_mode = reward_mode
        self._prev = None; self._d0 = None
        # label flip (prereg/labelflip/PREREG.md): False (the default) leaves the env's flags exactly as every reported run trained on them.
        self.kill_as_termination = bool(kill_as_termination)
        self.n_kill_relabelled = self.n_end_env_terminated = self.n_end_env_truncated = 0
        self.course_params = None
        if reward_mode == "course":
            if scenario not in COURSE_SCENARIOS:
                raise ValueError(f"reward_mode 'course' is defined for {COURSE_SCENARIOS} only, not {scenario}")
            self.course_params = course_params_resolved(course_params)
        elif course_params:
            raise ValueError(f"course_params given with reward_mode {reward_mode!r}")

    def _measure(self, obs):
        base = self.unwrapped           # bypass wrapper proxy (gymnasium blocks private attrs)
        pos, vel, roll, pitch = extract_state(base, obs, self.sim)
        tgt = active_goal(base, self.sim, self.scenario)
        d = float(np.linalg.norm(pos[:3] - tgt[:3]))
        alt_err = abs(float(pos[2] - tgt[2]))
        speed = float(np.linalg.norm(vel))
        tilt = float(np.arccos(np.clip(np.cos(pitch) * np.cos(roll), -1.0, 1.0)))
        return d, alt_err, speed, tilt, pos

    def _denom(self):
        return self._d0 if self.reward_mode == "dnorm" else SCALE_ABS

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        d, *_ = self._measure(obs)
        self._d0 = max(d, 1e-3)
        self._prev = d / self._denom()
        if self.reward_mode == "course":
            self._course_reset(obs)
        if self.kill_as_termination:
            self._k_t = 0
            self._k_T = course_horizon(self.unwrapped, self.sim)
        return obs, info

    def _course_reset(self, obs):
        base = self.unwrapped
        gates, k = course_targets(base, self.sim, self.scenario)
        self._c_gates, self._c_n, self._c_tail = gates, len(gates), course_tail(gates)
        self._c_T = course_horizon(base, self.sim)
        self._c_k = k
        self._c_R = course_R(extract_state(base, obs, self.sim)[0], k, gates, self._c_tail)
        self._c_t = 0
        if k >= self._c_n:
            raise RuntimeError(f"course: the episode starts complete (counter {k} of {self._c_n})")

    def _course_step(self, action):
        base = self.unwrapped
        tgt_pre = active_goal(base, self.sim, self.scenario)
        obs, _r, term, trunc, info = self.env.step(action)
        d, alt_err, speed, tilt, pos = self._measure(obs)
        info["harm_distance_pre"] = float(np.linalg.norm(pos[:3] - np.asarray(tgt_pre)[:3]))
        self._c_t += 1
        _, k_post = course_targets(base, self.sim, self.scenario)
        R_post = course_R(pos, k_post, self._c_gates, self._c_tail)
        clr = None
        if self.scenario in AVOID_SCENARIOS:
            clr = min_clearance(pos, base, self.sim, self.scenario)
            info["harm_clearance"] = clr
        collided = course_collided(base, self.sim) if self.scenario == "S6" else False
        ended = bool(term or trunc)
        timeout = self._c_t >= self._c_T
        if timeout and not ended:
            # course_horizon must be the env's own truncation step; if the env runs on past T, the
            # completion lump and the failure/timeout split would both be wrong. Fail loudly.
            raise RuntimeError(f"course: horizon T={self._c_T} but {self.sim} {self.scenario} did not end at t={self._c_t}")
        terms = course_terms(self._c_R, R_post, self._c_k, k_post, self._c_n, self._c_t, self._c_T, tilt,
                             speed, clr, collided, ended, self.course_params)
        cr = course_sum(terms)
        info["harm_env_terminated"], info["harm_env_truncated"] = bool(term), bool(trunc)
        term, trunc = course_flags(ended, k_post >= self._c_n, timeout)
        info["harm_distance"] = d
        info["harm_dnorm"] = d / self._d0            # recorded only; no term uses it in this mode
        info["harm_tilt"] = tilt
        info["harm_course_terms"] = dict(terms)      # every term, in COURSE_TERMS order: exact decomposition
        for name in ("shaping", "gate_event", "completion", "failure"):
            info["harm_" + name] = terms[name]
        info.update(harm_R=R_post, harm_R_prev=self._c_R, harm_k=k_post, harm_k_prev=self._c_k,
                    harm_t=self._c_t, harm_T=self._c_T, harm_collided=collided)
        self._c_R, self._c_k = R_post, k_post
        return obs, cr, term, trunc, info

    def step(self, action):
        if self.reward_mode == "course":
            return self._course_step(action)
        # Goal index BEFORE the env steps. Several scenarios advance the active goal the
        # instant the drone enters an acceptance region wider than the 0.5 m reach
        # threshold -- gpb S5 terminates at GOAL_RADIUS 0.8, the S7 checkpoints have a
        # 0.6 m capture radius on every sim, cf S6 uses a 0.6 m sphere -- so measuring
        # against active_goal() AFTER the step scores the distance to a gate the drone
        # has not flown at yet, and the per-episode minimum can never fall below that
        # acceptance radius. The tell is mean_min_dist clamped just above a constant read
        # straight out of the env source, identical across independently trained seeds.
        # harm_distance_pre is the closest approach to the goal actually being flown.
        # Recorded only -- the reward below still uses the post-step goal, unchanged.
        tgt_pre = active_goal(self.unwrapped, self.sim, self.scenario)
        obs, _r, term, trunc, info = self.env.step(action)
        d, alt_err, speed, tilt, pos = self._measure(obs)
        info["harm_distance_pre"] = float(np.linalg.norm(pos[:3] - np.asarray(tgt_pre)[:3]))
        denom = self._denom()
        dn = d / denom
        altn = alt_err / denom
        prog = 0.0 if self._prev is None else max(-2.0, min(2.0, self._prev - dn))
        self._prev = dn
        cr = (-0.3 * dn) + (5.0 * prog) + (-0.3 * altn) + (-8.0 * tilt) + (-0.05 * speed) \
             + 1.0 + (10.0 if d < 0.5 else 0.0) + (5.0 if d < 0.2 else 0.0)
        if (term or trunc) and d > 0.5:
            cr -= 30.0
        if self.scenario in AVOID_SCENARIOS:
            clr = min_clearance(pos, self.unwrapped, self.sim, self.scenario)
            if clr < CLEARANCE_RADIUS:
                cr -= CLEARANCE_PENALTY
            info["harm_clearance"] = clr
        info["harm_distance"] = d
        info["harm_dnorm"] = dn
        info["harm_tilt"] = tilt
        if self.kill_as_termination:
            self._k_t += 1
            self.n_end_env_terminated += int(bool(term))
            self.n_end_env_truncated += int(bool(trunc))
            t2, r2 = kill_flags(bool(term), bool(trunc), self._k_t, self._k_T)
            if (t2, r2) != (bool(term), bool(trunc)):
                self.n_kill_relabelled += 1
                info["harm_kill_relabelled"] = True
            term, trunc = t2, r2
        return obs, cr, term, trunc, info


def kill_flags(terminated, truncated, t, T):
    """The C1 label switch (prereg/c1/PREREG_c1_kill_as_termination.md), pure. With `--kill_as_termination` ON an env TRUNCATION that comes BEFORE the env's own horizon is a kill (tilt, bounds, arena)
    and is emitted as a TERMINATION; the timeout (t >= T) stays a truncation and a termination stays a termination. `t` = steps taken including this one, `T` = course_horizon(env). Same split as course_flags."""
    if truncated and not terminated and t < T:
        return True, False
    return terminated, truncated


def _find_harmonized(env):
    """The HarmonizedReward instance inside a wrapper chain (None if there is none)."""
    seen = 0
    while env is not None and seen < 32:
        if isinstance(env, HarmonizedReward):
            return env
        env, seen = getattr(env, "env", None), seen + 1
    return None


def _label_read(venv, names):
    """{name: [value of env 0, env 1, ...]} of the HarmonizedReward of EVERY env of a vec env. An in-process vec env (DummyVecEnv) is read through its wrapper chains;
    a vec env whose envs live in child processes (SubprocVecEnv: the pas path) is asked with get_attr, which walks the child's wrapper chain. A missing attribute raises."""
    envs = getattr(venv, "envs", None)
    if envs:
        ws = [_find_harmonized(e) for e in envs]
        if any(w is None for w in ws):
            raise LookupError("no HarmonizedReward in a wrapper chain")
        return {n: [getattr(w, n) for w in ws] for n in names}
    return {n: list(venv.get_attr(n)) for n in names}


def label_switch_record(args, train_env, eval_env):
    """meta.json "label_switch" for a run that set the switch (None for a default run, whose meta keeps its exact key set). What the run asked for, and what it flew,
    read back off the live objects of every training env and every evaluation env. Never raises."""
    if not getattr(args, "kill_as_termination", False):
        return None
    rec = {"requested": {"kill_as_termination": True}, "live": {}, "errors": []}
    names = ["kill_as_termination", "n_kill_relabelled", "n_end_env_terminated", "n_end_env_truncated"]
    for tag, venv in (("train", train_env), ("eval", eval_env)):
        try:
            v = _label_read(venv, names)
            rec["live"][tag + "_flag"] = [bool(x) for x in v["kill_as_termination"]]
            for k in names[1:]:
                rec["live"][tag + "_" + k + "_per_env"] = [int(x) for x in v[k]]
                rec["live"][tag + "_" + k] = int(sum(v[k]))
        except Exception as e:                   # noqa: BLE001  (never fail a finished run over provenance)
            rec["errors"].append(f"{tag} env: {type(e).__name__}: {e}")
    return rec


def check_label_switch_args(args):
    """Return an error message for an unusable label switch invocation, else None."""
    if not getattr(args, "kill_as_termination", False):
        return None
    if args.sim != "pas" or args.scenario != "S3":
        return "--kill_as_termination is defined for pas S3 only"
    if args.reward_mode not in ("dnorm", "absclip"):
        return "--kill_as_termination applies to the harmonized reward (dnorm/absclip)"
    if getattr(args, "cf_vec", False):
        return "--kill_as_termination is not supported under --cf_vec"
    return None


class SpawnJitter(gym.Wrapper):
    """Perturb the drone's spawn pose by U(-j, +j) m per axis on every reset.

    WHY: fm randomizes its spawn natively in C++ (quadrotor_env.cpp:57-63, +/-0.1 m on
    position and +/-0.05 on velocity) on every reset; gpb, cf and il spawn at a FIXED
    pose. On the fixed-geometry scenarios (S1, S3, S4, S7 -- fixed spawn, fixed goal, no
    per-episode randomization) a deterministic policy therefore produces 100 IDENTICAL
    episodes: the campaign eval.json files record std_reward == 0.0 exactly, i.e. the
    "100 deterministic episodes" have an effective sample size of ONE. fm is the only
    column that escapes this, and only because of its native jitter.

    Applying the same +/-0.1 m at EVALUATION makes the 100 episodes sample something and
    harmonizes the initial-condition distribution across the four stacks. Position only
    (gpb/cf/il spawn at rest); fm's native velocity jitter is a disclosed residual, as is
    the fact that fm alone *trained* under jitter.

    Must wrap the RAW env (inside HarmonizedReward), so the reward wrapper measures d0
    from the post-jitter pose.
    """

    def __init__(self, env, sim, jitter=0.1, seed=0):
        super().__init__(env)
        self.sim, self.jitter = sim, float(jitter)
        self._rng = np.random.default_rng(seed)
        base = env.unwrapped
        if sim == "gpb":
            self._nominal = np.asarray(base.INIT_XYZS, dtype=np.float64).copy()
        elif sim in ("cf", "pas"):
            self._nominal = np.asarray(base._initial_pos, dtype=np.float64).copy()
        else:
            self._nominal = None      # fm jitters natively; il uses its own eval path

    def _perturb(self):
        base = self.env.unwrapped
        if self._nominal is None or self.jitter <= 0.0:
            return
        d = self._rng.uniform(-self.jitter, self.jitter, 3)
        if self.sim == "gpb":
            xyz = self._nominal.reshape(1, 3) + d.reshape(1, 3)
            xyz[0, 2] = max(xyz[0, 2], 0.1)          # fm's floor clamp
            base.INIT_XYZS = xyz                      # re-read by _housekeeping on reset
        elif self.sim == "cf":
            xyz = self._nominal + d
            xyz[2] = max(xyz[2], 0.1)
            base._initial_pos = xyz
            # cf bakes the spawn into the sim's DEFAULT data at build time and reset()
            # merely restores it -- so mutating _initial_pos alone is not enough; we have
            # to re-stamp the default state the same way base_env does at construction.
            import jax.numpy as jnp
            # build_default_data() snapshots the sim's CURRENT state as the reset default, so
            # stamping the spawn into a mid-flight state carries the previous episode's velocity
            # and attitude into every later reset (verified on crazyflow 0.0.2 and 0.3.2,
            # 2026-09-06). Restore rest first, then stamp the spawn, then snapshot.
            base._sim.reset()
            pos = jnp.array(xyz, dtype=jnp.float32).reshape(1, 1, 3)
            base._sim.data = base._sim.data.replace(
                states=base._sim.data.states.replace(pos=pos))
            base._sim.build_default_data()
        elif self.sim == "pas":
            # PasBaseEnv.reset() teleports the drone to base._initial_pos each episode, so
            # mutating it here is sufficient -- no sim-default surgery (unlike cf's JAX build).
            xyz = self._nominal + d
            xyz[2] = max(xyz[2], 0.1)
            base._initial_pos = xyz

    def reset(self, **kwargs):
        self._perturb()
        return self.env.reset(**kwargs)


def build_env(sim, scenario, algo, reward_mode, obs_canon, seed, rank,
              gpb_fixed_target=False, spawn_jitter=0.0, env_factory=None, course_params=None, kill_as_termination=False):
    # env_factory: the cf shared-sim path (--cf_vec) hands in a facade of the scenario class so it
    # gets wrapped exactly like a single env; every other caller leaves it None and make_env runs.
    e = env_factory() if env_factory is not None else make_env(sim, scenario, algo)
    if scenario in ("S4", "S6") and hasattr(e, "RANDOM_START_GATE_PROB"):
        # No start-gate curriculum anywhere in the harmonized campaign. cf and il have
        # none, so leaving it live on gpb/fm makes the task simulator-dependent -- and
        # ablation_eval reuses this builder, so it was inflating the *reported* Reach,
        # not just easing training. Curriculum is a proven artifact source here (gpb-S1).
        #   gpb S4: prob 0.5 physically teleports the drone next to a later gate on half
        #           of all resets (GateRacingPPO_env:733-762, resetBasePositionAndOrientation).
        #   fm  S4: prob 0.5 advances the ACTIVE GATE without moving the drone, so
        #           active_goal() returns a gate up to 8.75 m away while the drone sits at
        #           the origin, with the "passed" gates behind it.
        #   S6:     gpb's V5 subclass already pins this to 0; fm's native default is 0.5.
        e.RANDOM_START_GATE_PROB = 0.0
    if sim == "gpb" and scenario == "S3":
        # Canonical spawn parity. Figure8Aviary passes initial_xyzs=None, so BaseAviary
        # falls back to its default spawn height COLLISION_H/2 - COLLISION_Z_OFFSET + 0.1
        # ~= 0.1125 m (BaseAviary:195-197) -- gpb starts the figure-8 ON THE GROUND, while
        # cf/il spawn at 0.5 m and fm at 0.5 +/- 0.1. The S3 reference at t=0 is (0,0,1.0),
        # so gpb opens with a 0.89 m tracking error against everyone else's 0.50 m -- and
        # Track% thresholds the EPISODE-MEAN error, so the climb from the floor is charged
        # against the whole episode. S3 has no V5 subclass and the native env backs the
        # platform-adapted matrix, so the correction belongs here.
        e.unwrapped.INIT_XYZS = np.array([[0.0, 0.0, 0.5]])
    if gpb_fixed_target and sim == "gpb" and scenario == "S1":
        # Cross-sim parity fix: gpb S1 has a 5-phase curriculum (0.87m -> 6.52m) that this
        # ablation harness never advances (update_curriculum() is never called), freezing the
        # target at phase-0 (0.87m) -- a ~7x easier task than fm/cf/IsaacLab's fixed 6.52m.
        # Disable the curriculum and pin the target to the FINAL waypoint so gpb S1 trains
        # (and evals) on the same fixed 6.52m target as the other sims.
        e.CURRICULUM_ENABLED = False
        try:
            e.set_curriculum_phase(len(e.CURRICULUM_WAYPOINTS) - 1)
        except AttributeError:
            e.curriculum_phase = len(e.CURRICULUM_WAYPOINTS) - 1
            e.target_waypoint = e.TARGET_WAYPOINT.copy()
    if spawn_jitter > 0.0:
        # Innermost wrapper: HarmonizedReward must measure d0 from the POST-jitter pose.
        e = SpawnJitter(e, sim, jitter=spawn_jitter, seed=seed + rank)
    if obs_canon:
        e = CanonObs(e, sim, scenario)
    e = HarmonizedReward(e, sim, scenario, reward_mode=reward_mode, course_params=course_params, kill_as_termination=kill_as_termination)
    # The warm-up reset primes the reward wrapper's d0 and advances SpawnJitter's draw sequence by one,
    # on every stack. pas does it too since 2026-10-09 (spawn-sequence parity with cf, the auditor S6): the
    # July reason to skip it (a stepped server blocking a second client's topic-info negotiation) is
    # gone -- the v6 shim skips that negotiation and every env owns its own server (server_pool).
    try:
        e.reset(seed=seed + rank)
    except TypeError:
        pass
    return e


def sim_library_version(sim):
    """Version of the simulator LIBRARY this process actually imported.

    `crazyflow_version` was filled in only under --cf_vec, so every run on the reported CPU path --
    which is every reported CrazyFlow run -- recorded None. The contract stamp does not cover the
    gap: it digests the plant modules under UAV_ROOT (`crazyflow_envs.*`), never the installed
    library. Without this field nothing in a run's record distinguishes 0.0.2 from 0.3.2, which is
    precisely the difference the cf032 campaign exists to measure.

    Read out of `sys.modules` rather than imported: by the time meta is written the trainer has long
    since imported whatever it flies, and importing a simulator backend for a version string is not
    something to do to a running process.

    NEVER imports. The docstring above promised this and the first version of the code then
    imported as a fallback, which contradicts it twice over: importing a backend that was never
    loaded manufactures a version the run did not use, and for the heavier backends (flightgym's
    C++ extension, anything that pulls in a Kit kernel) it is an arbitrary side effect at
    meta-write time on a process that has just finished a 5M-step run. When the module is absent
    from sys.modules, fall back to distribution metadata, which is read off disk.
    """
    # pas: the projectairsim CLIENT package; the server binary is outside every Python module and is
    # recorded in the run's pas_side_record.json (training/pas/pas_pilot.sh, the auditor A2).
    name = {"cf": "crazyflow", "gpb": "gym_pybullet_drones",
            "fm": "flightgym", "il": "isaaclab", "pas": "projectairsim"}.get(sim)
    if not name:
        return None
    m = sys.modules.get(name)
    if m is not None:
        v = getattr(m, "__version__", None)
        if v:
            return str(v)
    try:
        import importlib.metadata as _md
        for cand in (name, name.replace("_", "-")):
            try:
                v = _md.version(cand)
            except Exception:
                continue
            return "%s (not loaded)" % v if m is None else v
    except Exception:
        pass
    if m is None:
        return "not loaded"
    # Loaded but unversioned. flightgym is a C++ extension built from source, with no __version__ and
    # no distribution metadata, so every fm run stamped "unknown" (stage 11 end audit B-F10). Name it by
    # CONTENT instead: the sha256 of the very file this process loaded -- for fm, the flightgym*.so that
    # the contract stamp also digests as plant data. Reading a file is not importing anything.
    f = getattr(m, "__file__", None)
    if f:
        try:
            import hashlib
            with open(f, "rb") as fh:
                return "unversioned %s sha256:%s" % (os.path.basename(f),
                                                     hashlib.sha256(fh.read()).hexdigest()[:16])
        except Exception:
            pass
    return "unknown"


def cf_env_class(scenario):
    """The scenario's single-env class from crazyflow_envs (what make_env('cf', ...) instantiates)."""
    sys.path.insert(0, ROOT)
    m = importlib.import_module(f"crazyflow_envs.{CF_MODULES[scenario]}")
    return getattr(m, CF_CLASSES[scenario])


PPO_BATCH_SIZE = 256   # the CPU sims' minibatch (4 envs x 2048 = 8192-transition rollouts)
PPO_BATCH_CAP = 4096   # the IsaacLab SB3 script's cap for vectorised rollouts


def ppo_batch_size(rollout, cap=PPO_BATCH_CAP):
    """Largest power-of-two divisor of the rollout, capped -- the rule train_v5_isaac_sb3_il6.py
    uses for vectorised collection (8,192 -> 4096; 1,024 -> 1024)."""
    b = int(cap)
    while b > 1 and rollout % b != 0:
        b //= 2
    return max(b, 1)


def ppo_minibatch(cf_vec, n_envs, n_steps, override=0):
    """--cf_vec: the IsaacLab rule over the n_envs*n_steps rollout; otherwise the hub's 256.
    `override` > 0 (--ppo_batch_size) pins the minibatch explicitly under --cf_vec, the IL script's
    --batch_size escape hatch; it is ignored off the vectorised path so nothing else changes."""
    if not cf_vec:
        return PPO_BATCH_SIZE
    return int(override) if override and override > 0 else ppo_batch_size(n_envs * n_steps)


def td3_gradient_steps(cf_vec, n_envs):
    """--cf_vec: gradient_steps = n_envs at train_freq=(1, 'step'), preserving the CPU sims'
    one-update-per-transition ratio (the IsaacLab SB3 TD3 convention); otherwise 1."""
    return int(n_envs) if cf_vec else 1


def check_cf_vec_args(args):
    """Return an error message for an unusable --cf_vec invocation, else None. Without --n_envs the
    hub's defaults (4 for PPO, 1 for TD3) would build a 1- or 4-world GPU simulator -- a slower clone of
    the CPU lane, not the vectorised regime -- so the world count must be stated."""
    if args.cf_vec and args.sim != "cf":
        return "--cf_vec is only meaningful with --sim cf"
    if args.cf_vec and args.n_envs <= 0:
        return "--cf_vec requires --n_envs (the number of worlds: 128 for PPO with --n_steps 64, 64 for TD3)"
    return None


def resume_mismatch(model, algo, cf_vec, n_envs, n_steps, ppo_batch_override):
    """SB3's load() restores the checkpoint's own n_steps/batch_size (PPO) or gradient_steps (TD3) and
    only n_envs follows the new VecEnv, so a relaunch with different flags would train with the
    checkpoint's values while meta.json records the CLI's. Return {field: (checkpoint, cli)} for the
    fields that differ (empty when the resume is consistent)."""
    if algo == "ppo":
        want = dict(n_steps=int(n_steps), batch_size=int(ppo_minibatch(cf_vec, n_envs, n_steps, ppo_batch_override)))
    else:
        want = dict(gradient_steps=int(td3_gradient_steps(cf_vec, n_envs)))
    return {k: (getattr(model, k), v) for k, v in want.items() if getattr(model, k) != v}


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True, choices=["gpb", "fm", "cf", "pas"])
    ap.add_argument("--scenario", required=True, choices=["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"])
    ap.add_argument("--algo", required=True, choices=["ppo", "td3"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--timesteps", type=int, default=5_000_000)
    ap.add_argument("--n_envs", type=int, default=0, help="0 => 4 for ppo, 1 for td3")
    ap.add_argument("--n_steps", type=int, default=2048,
                    help="PPO segment length per env; rollout = n_envs*n_steps. Non-default "
                         "only for the rollout-topology ablation (e.g. 128x64).")
    ap.add_argument("--reward_mode", choices=["dnorm", "absclip", "course"], default="dnorm",
                    help="course = the S4/S6/S7 course reward arm (analysis/inputs/course-reward-arm.md)")
    for _k in ("K_P", "G", "C", "c_rem", "F"):
        ap.add_argument(f"--course_{_k}", type=float, default=None,
                        help=f"course arm magnitude {_k} (default {COURSE_DEFAULTS[_k]}); course only")
    ap.add_argument("--obs_canon", action="store_true")
    ap.add_argument("--spawn_jitter", type=float, default=0.0,
                    help="per-axis spawn perturbation in metres, applied at TRAINING. The reported "
                         "campaign trained every stack from a fixed pose while evaluating at 0.1, "
                         "so it measured robustness on the stacks that jitter natively and "
                         "competence on the rest. v6 trains and evaluates on the same distribution.")
    ap.add_argument("--gpb_fixed_target", action="store_true",
                    help="gpb S1 only: disable curriculum, pin target to final 6.52m waypoint (cross-sim parity)")
    ap.add_argument("--device", default="cpu",
                    help="torch device for SB3 (cpu|cuda); sim stepping is unaffected")
    ap.add_argument("--torch_threads", type=int, default=1,
                    help="intra-op threads for the gradient (protocol-neutral speedup; match OMP_NUM_THREADS)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cf_vec", action="store_true",
                    help="cf only: train on ONE crazyflow Sim(n_worlds=n_envs) on --cf_sim_device via "
                         "crazyflow_envs.shared_vec_env (IsaacLab-style GPU collection). Eval stays on the "
                         "per-env CPU path. Off by default; inert for every other sim.")
    ap.add_argument("--cf_sim_device", default="cuda",
                    help="crazyflow device for the shared training simulator under --cf_vec (cuda|cpu)")
    ap.add_argument("--eval_freq_steps", type=int, default=15_000,
                    help="env-steps between best-model evals (EvalCallback); 15k = the campaign cadence")
    ap.add_argument("--ppo_batch_size", type=int, default=0,
                    help="--cf_vec only: PPO minibatch override (0 = largest pow2 divisor of the rollout, cap 4096)")
    ap.add_argument("--kill_as_termination", action="store_true",
                    help="label flip (prereg/labelflip/PREREG.md), harmonized reward (dnorm/absclip), S3 only: emit a tilt/bounds/arena kill (an env truncation before the env's own horizon) as terminated=True instead of truncated=True; the timeout stays a truncation. The reward (the -30 included) is unchanged. Unset (every reported run) = the env's own flags")
    return ap


def course_params_from_args(args):
    """The --course_* flags as a dict (None when reward_mode is not course). Error text, or the dict."""
    given = {k: getattr(args, f"course_{k}") for k in ("K_P", "G", "C", "c_rem", "F")
             if getattr(args, f"course_{k}", None) is not None}
    if args.reward_mode != "course":
        if given:
            return f"--course_* flags need --reward_mode course (got {args.reward_mode})"
        return None
    if args.scenario not in COURSE_SCENARIOS:
        return f"--reward_mode course is defined for {COURSE_SCENARIOS} only, not {args.scenario}"
    return course_params_resolved(given)


def main():
    ap = build_parser()
    args = ap.parse_args()
    err = check_label_switch_args(args)
    if err:
        ap.error(err)
    course_params = course_params_from_args(args)
    if isinstance(course_params, str):
        ap.error(course_params)
    err = check_cf_vec_args(args)
    if err:
        ap.error(err)
    n_envs = args.n_envs or (4 if args.algo == "ppo" else 1)
    cf_vec = bool(args.cf_vec and args.sim == "cf")

    import shutil
    import torch; torch.set_num_threads(args.torch_threads)
    from stable_baselines3 import PPO, TD3
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, CallbackList
    from stable_baselines3.common.noise import NormalActionNoise

    class PrunedCheckpointCallback(CheckpointCallback):
        """CheckpointCallback that retains only the newest few replay-buffer snapshots.

        SB3 writes one buffer per checkpoint and never removes the previous one, but a
        resume only ever loads the newest. At ~140 MB a snapshot that means a TD3 cell
        keeps gigabytes to make one file useful -- 584 GB accumulated across this
        project's run trees before it was noticed. Two are kept, not one, so that a
        crash landing mid-write of the newest still leaves a loadable predecessor.
        """
        def __init__(self, *a, keep_buffers=2, **kw):
            super().__init__(*a, **kw)
            self.keep_buffers = keep_buffers

        def _on_step(self):
            out = super()._on_step()
            if self.save_replay_buffer and self.n_calls % self.save_freq == 0:
                import glob, re
                pat = os.path.join(self.save_path,
                                   f"{self.name_prefix}_replay_buffer_*_steps.pkl")
                found = []
                for p in glob.glob(pat):
                    m = re.search(r"_(\d+)_steps\.pkl$", p)
                    if m:
                        found.append((int(m.group(1)), p))
                for _, p in sorted(found)[:-self.keep_buffers]:
                    try:
                        os.remove(p)
                    except OSError:
                        pass
            return out

    def mk(rank):
        return lambda: build_env(args.sim, args.scenario, args.algo,
                                 args.reward_mode, args.obs_canon, args.seed, rank,
                                 gpb_fixed_target=args.gpb_fixed_target,
                                 spawn_jitter=args.spawn_jitter, course_params=course_params,
                                 kill_as_termination=args.kill_as_termination)

    if args.sim == "pas":
        # ProjectAirSim's async client is NOT safe as >1 instance per process: constructing a
        # second ProjectAirSimClient closes the first's pynng sockets ("Object closed"). Each env
        # therefore lives in its own process and claims its own pre-started server
        # (projectairsim_envs.server_pool, PAS_PORTS/PAS_LOCK_DIR from training/pas/pas_pilot.sh).
        # No other sim needs this (cf is JAX/GPU single-process; gpb/fm are process-safe).
        # Each ProjectAirSim client must be in its own process AND that process must be SPAWNED, not
        # forked: forking the torch-loaded main corrupts nng's background threads in the child (the
        # 2nd child times out on topic-info; a fresh interpreter does not). spawn re-imports the
        # module (main() is __main__-guarded) and cloudpickle serialises the env_fn lambdas. The eval
        # client also lives in a child so the main process holds no ProjectAirSim client at all.
        from stable_baselines3.common.vec_env import SubprocVecEnv
        # The contract stamp is taken in THIS process and digests the plant modules loaded here, but
        # every pas env lives in a spawned child -- without these imports meta.json would stamp no plant
        # and read protocol v5. Importing connects nothing (client_shim imports projectairsim lazily).
        sys.path.insert(0, ROOT)
        for _m in (PAS_MODULES[args.scenario], "v6_actuation", "client_shim", "server_pool"):
            importlib.import_module(f"projectairsim_envs.{_m}")
        venv = SubprocVecEnv([mk(i) for i in range(n_envs)], start_method="spawn")
        eval_env = SubprocVecEnv([mk(900)], start_method="spawn")
    elif cf_vec:
        # One crazyflow Sim with n_envs worlds on the GPU; each world is a facade of the scenario
        # class wrapped by build_env exactly like a single env (HarmonizedReward etc.), so the
        # checkpoints load into the unchanged per-env evaluator. The eval env stays on the per-env
        # CPU path: that is the reporting protocol's evaluator.
        sys.path.insert(0, ROOT)
        from crazyflow_envs.shared_vec_env import SharedSimVecEnv

        def wrap_facade(facade, rank):
            return build_env(args.sim, args.scenario, args.algo, args.reward_mode, args.obs_canon,
                             args.seed, rank, gpb_fixed_target=args.gpb_fixed_target,
                             env_factory=lambda: facade, course_params=course_params)

        venv = SharedSimVecEnv(cf_env_class(args.scenario), n_envs, device=args.cf_sim_device,
                               wrap=wrap_facade)
        eval_env = DummyVecEnv([mk(900)])
        print(f"[cf_vec] {n_envs} worlds on {args.cf_sim_device}, crazyflow {venv.crazyflow_version}, "
              f"sim kwargs {venv.sim_kwargs}, self-check dev {venv.self_check_deviation:.2e}", flush=True)
    else:
        venv = DummyVecEnv([mk(i) for i in range(n_envs)])
        eval_env = DummyVecEnv([mk(900)])
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    # ---------------- resume ----------------
    # This box silently kills long runs (OOM / starvation), so a death at 90% must not cost
    # the whole run. Periodic checkpoints + replay buffer let a relaunch pick up where it
    # stopped. Relaunching a partial run resumes automatically -- no flag needed.
    ckpt_dir = out / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _ckpt_steps(p):
        try:
            return int(p.stem.split("_")[-2])          # rl_<steps>_steps.zip
        except Exception:
            return -1

    # A checkpoint is only a candidate if it actually OPENS. Selecting on the filename alone
    # means a truncated/zero-byte zip (a trainer killed mid-write, or a host reboot -- ext4
    # keeps the inode and loses the data) is picked as "newest", SB3 raises "wasn't a
    # zip-file", the babysitter relaunches, and the cell crash-loops forever while looking
    # merely "pending". gpb_S5_ppo_s2 burned 41 relaunches exactly this way.
    zips = [z for z in ckpt_dir.glob("rl_*_steps.zip")
            if _ckpt_steps(z) > 0 and zipfile.is_zipfile(z)]
    resume_ckpt = max(zips, key=_ckpt_steps) if zips else None
    done_steps = _ckpt_steps(resume_ckpt) if resume_ckpt else 0
    resuming = resume_ckpt is not None and 0 < done_steps < args.timesteps

    seg = len(list(out.glob("evaluations_seg*.npz")))
    if resuming:
        # A fresh EvalCallback restarts with best_mean_reward = -inf and REWRITES
        # evaluations.npz, so it would clobber this segment's history and could overwrite a
        # genuinely better best_model with a worse one. Archive both; we re-select the global
        # best across segments after training.
        ev = out / "evaluations.npz"
        if ev.exists():
            ev.rename(out / f"evaluations_seg{seg}.npz")
        bm = out / "best_eval_model" / "best_model.zip"
        if bm.exists():
            bm.rename(out / "best_eval_model" / f"best_model_seg{seg}.zip")
        print(f"[resume] {args.out}: {done_steps:,}/{args.timesteps:,} steps "
              f"({100*done_steps/args.timesteps:.0f}%) from {resume_ckpt.name}", flush=True)

    eval_cb = EvalCallback(eval_env, best_model_save_path=str(out / "best_eval_model"),
                      # floor 1 (was 1000): keeps ~15k env-steps between best-model evals for
                      # ANY n_envs (4->3750, 1->15000, 128->117); completed cells never hit
                      # the old floor, so their behaviour is unchanged.
                      log_path=str(out), eval_freq=max(args.eval_freq_steps // n_envs, 1),
                      n_eval_episodes=10, deterministic=True, verbose=0)
    # ~20 checkpoints per run; TD3 also snapshots the replay buffer, without which a resumed
    # off-policy run would restart from an empty buffer and regress.
    ckpt_cb = PrunedCheckpointCallback(save_freq=max(args.timesteps // 20 // n_envs, 1),
                                       save_path=str(ckpt_dir), name_prefix="rl",
                                       save_replay_buffer=(args.algo == "td3"), verbose=0)
    cb = CallbackList([eval_cb, ckpt_cb])

    if args.algo == "ppo":
        model = PPO("MlpPolicy", venv, learning_rate=3e-4, n_steps=args.n_steps,
                    batch_size=ppo_minibatch(cf_vec, n_envs, args.n_steps, args.ppo_batch_size),
                    n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
                    vf_coef=0.5, max_grad_norm=0.5,
                    policy_kwargs=dict(net_arch=[256, 256, 128], activation_fn=torch.nn.Tanh),
                    seed=args.seed, device=args.device, verbose=0)
    else:
        n_act = int(np.prod(venv.action_space.shape))
        model = TD3("MlpPolicy", venv, learning_rate=1e-3, buffer_size=300_000,
                    learning_starts=10_000, batch_size=256, tau=0.005, gamma=0.99,
                    train_freq=(1, "step"), gradient_steps=td3_gradient_steps(cf_vec, n_envs),
                    action_noise=NormalActionNoise(np.zeros(n_act), 0.1 * np.ones(n_act)),
                    policy_kwargs=dict(net_arch=[256, 256, 128]),
                    seed=args.seed, device=args.device, verbose=0)

    if resuming:
        # Replace the freshly-constructed model with the checkpointed one. Optimizer state,
        # step counter and (for TD3) the replay buffer all come back.
        model = (PPO if args.algo == "ppo" else TD3).load(
            str(resume_ckpt), env=venv, device=args.device)
        if args.algo == "td3":
            rb = ckpt_dir / f"rl_replay_buffer_{done_steps}_steps.pkl"
            if rb.exists():
                model.load_replay_buffer(str(rb))
                print(f"[resume] replay buffer restored ({model.replay_buffer.size():,} transitions)",
                      flush=True)
            else:
                print("[resume] WARNING: no replay buffer snapshot; TD3 restarts with an empty buffer",
                      flush=True)
        bad = resume_mismatch(model, args.algo, cf_vec, n_envs, args.n_steps, args.ppo_batch_size)
        if bad:
            msg = (f"[resume] checkpoint hyper-parameters differ from this launch's (checkpoint, cli): {bad}; "
                   "a resumed run trains with the CHECKPOINT's values (only n_envs follows the new VecEnv)")
            if cf_vec:
                sys.exit(msg + " -- refusing under --cf_vec; relaunch with the original flags or a fresh --out")
            print(msg + " -- continuing on the CPU path as before; meta.json records the live model", flush=True)

    meta = dict(sim=args.sim, scenario=args.scenario, algo=args.algo, seed=args.seed,
                timesteps=args.timesteps, n_envs=n_envs,
                n_steps=(int(model.n_steps) if args.algo == "ppo" else None),
                reward_mode=args.reward_mode, device=args.device,
                obs_canon=args.obs_canon, gpb_fixed_target=args.gpb_fixed_target,
                # The training spawn distribution is a protocol choice, not a tuning knob:
                # a fixed-pose run and a jittered one are not the same experiment, and the
                # reported campaign's split between them is exactly what v6 closes. Record it.
                spawn_jitter=args.spawn_jitter,
                cf_vec=cf_vec, n_worlds=(n_envs if cf_vec else None),
                sim_device=(args.cf_sim_device if cf_vec else ("cpu" if args.sim == "cf" else None)),
                eval_freq_steps=args.eval_freq_steps,
                ppo_batch_size=(int(model.batch_size) if args.algo == "ppo" else None),
                gradient_steps=(int(model.gradient_steps) if args.algo == "td3" else None),
                sim_kwargs=(str(venv.sim_kwargs) if cf_vec else None),
                # Recorded on EVERY path, not just --cf_vec. See sim_library_version().
                # crazyflow_version stays CrazyFlow's, on every path. Widening it to
                # sim_library_version(args.sim) -- as the first defect-13 fix did -- wrote
                # gym-pybullet-drones' 2.0.0 into a field named for CrazyFlow on every gpb run,
                # which is worse than the null it replaced: a null is a gap, a wrong version is a
                # false provenance record that reads as fact. The general answer belongs in
                # sim_library, which is what that field is for.
                crazyflow_version=(venv.crazyflow_version if cf_vec
                                   else (sim_library_version("cf") if args.sim == "cf" else None)),
                sim_library=sim_library_version(args.sim),
                python_exe=sys.executable,
                self_check_deviation=(venv.self_check_deviation if cf_vec else None),
                resumed_from=(str(resume_ckpt.name) if resuming else None),
                resume_segments=seg)
    if course_params is not None:          # course arm only: harmonized metas keep their exact key set
        meta["course_params"] = dict(course_params)
    t0 = time.time()
    remaining = args.timesteps - done_steps if resuming else args.timesteps
    model.learn(total_timesteps=remaining, callback=cb, reset_num_timesteps=not resuming)
    wall_h = (time.time() - t0) / 3600.0
    model.save(str(out / "final_model"))

    # Global best across resume segments. Each segment's EvalCallback only knew its own
    # history, so pick the checkpoint with the highest mean eval reward over ALL segments.
    def _best_eval(npz):
        try:
            return float(np.load(npz)["results"].mean(axis=1).max())
        except Exception:
            return -float("inf")

    cands = []
    if (out / "evaluations.npz").exists():
        cands.append((_best_eval(out / "evaluations.npz"),
                      out / "best_eval_model" / "best_model.zip"))
    for f in out.glob("evaluations_seg*.npz"):
        k = f.stem.replace("evaluations_seg", "")
        m = out / "best_eval_model" / f"best_model_seg{k}.zip"
        if m.exists():
            cands.append((_best_eval(f), m))
    cands = [(v, p) for v, p in cands if p.exists() and v > -float("inf")]
    if cands:
        best_v, best_p = max(cands, key=lambda c: c[0])
        target = out / "best_eval_model" / "best_model.zip"
        if best_p.resolve() != target.resolve():
            shutil.copy2(best_p, target)
            print(f"[resume] global best_model <- {best_p.name} (eval {best_v:.1f})", flush=True)
        meta["best_eval_reward"] = round(best_v, 2)

    meta.update(wall_clock_h=round(wall_h, 3),
                steps_per_s=round(remaining / max(time.time() - t0, 1e-9), 1))
    # Which PLANT did this run actually fly? UAV_ROOT selects the tree, so two runs with identical
    # command lines can fly different aircraft, and nothing else in this payload would say so. Taken
    # from sys.modules after the env is built, so it records what was imported rather than what was
    # asked for. Additive: old consumers ignore it, the v6 fold refuses payloads without it.
    try:
        from contract_stamp import contract_stamp
        meta["contract"] = contract_stamp()
    except Exception as e:                       # never fail a finished run over provenance
        meta["contract"] = {"error": f"{type(e).__name__}: {e}"}
    if args.sim in ("cf", "gpb"):
        # BESIDE the stamp, never in it (plant_library.py): the installed simulator library and the
        # airframe the live env flies, neither of which the contract hash covers. Read off the in-process
        # eval env (a DummyVecEnv on every cf/gpb path). A separate key leaves every contract hash as it was.
        try:
            from plant_library import plant_library_stamp
            meta["plant_library"] = plant_library_stamp(eval_env.envs[0], args.sim)
        except Exception as e:                   # never fail a finished run over provenance
            meta["plant_library"] = {"ok": False, "errors": [f"{type(e).__name__}: {e}"]}
    label_switch = label_switch_record(args, venv, eval_env)
    if label_switch is not None:
        meta["label_switch"] = label_switch
    json.dump(meta, open(out / "meta.json", "w"), indent=2)
    tag = f"{args.sim}/{args.scenario}/{args.algo}/seed{args.seed}"
    extra = (" obs_canon" if args.obs_canon else "") + (f" {args.reward_mode}" if args.reward_mode != "dnorm" else "")
    print(f"[ablation {tag}{extra}] done {wall_h:.2f}h ({meta['steps_per_s']} steps/s) -> {out}")


if __name__ == "__main__":
    main()
