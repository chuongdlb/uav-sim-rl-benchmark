"""Sim-to-sim transfer of PPO policies (evaluation only): the pure parts of the kit (PREREG.md).

Nothing here imports a simulator, so the tests run on the Mac:
  * the action maps of the rotor-level stacks (gpb, fm, pas, IsaacLab arm R), written from the v6 adapters, and the check that they send the same normalised action to the same thrust fraction u;
  * `find_channel_map`: whether the rotor channels of two stacks can be matched by a signed permutation, from measured per-channel body-torque signatures (a pair with no such map is infeasible, never forced);
  * the canonical state record CS (what an adapter reads from the TARGET stack) and the rule of the adapter (the SOURCE stack's own observation function applied to CS, never learned);
  * the reading: the paper's detection rule (unpaired exact permutation, p < 0.05 and |difference| >= 10), why the paired sign-flip test cannot be the rule at n = 5, and what the rule can see.
"""
import itertools
import math
from dataclasses import dataclass, field

import numpy as np

# ---- the v6 contract constants (the same values as every stack's v6_actuation.py; a test compares the files on the box)
DC = 0.7992
DD = 0.1004
TAU_M = 0.0649
ALPHA = 0.05
MARGIN = 10.0


# ---- action maps: normalised action a in [-1, 1]^4 -> the thrust fraction u_i of each rotor (T_i = (1 + u_i) W/4)
def u_of_action(a):
    a = np.clip(np.asarray(a, np.float64).reshape(-1)[:4], -1.0, 1.0)
    c = a.mean()
    return DC * c + DD * (a - c)


def gpb_rpm_factor(a):
    """gym-pybullet: rpm = hover_rpm * sqrt(1 + u) (thrust goes as rpm^2): returns the factor, so thrust fraction = factor^2 - 1 = u."""
    return np.sqrt(1.0 + u_of_action(a))


def fm_cpp_action(a):
    """Flightmare: a_cpp = u / 2 against thrust = act_mean + act_std * a_cpp = (W/4)(1 + 2 a_cpp)."""
    return u_of_action(a) * 0.5


def pas_signal(a):
    """ProjectAirSim: rotor control signal s = (1 + u)/2 against thrust = s * W/2."""
    return (1.0 + u_of_action(a)) * 0.5


def thrust_fraction_gpb(a):
    return gpb_rpm_factor(a) ** 2 - 1.0


def thrust_fraction_fm(a):
    return 2.0 * fm_cpp_action(a)


def thrust_fraction_pas(a):
    return 2.0 * pas_signal(a) - 1.0


# ---- the IsaacLab matrix row is body-moment [collective, mx, my, mz]; arm R is rotor. The two are one linear map before the clamp
# (il_interface.equivalent_moment_action): X layout (+,+,-,-)/(+,-,-,+) and spin (+,-,+,-) of the il-interface kit.
IL_X = (+1.0, -1.0, -1.0, +1.0)
IL_Y = (+1.0, +1.0, -1.0, -1.0)
IL_S = (+1.0, -1.0, +1.0, -1.0)


def il_rotor_from_moment(c, r, p, y):
    return np.array([c + r * IL_Y[k] - p * IL_X[k] + y * IL_S[k] for k in range(4)])


def il_moment_from_rotor(a):
    """The exact inverse: every output lies in [-1, 1] when the rotor commands do (mean of four numbers in [-1, 1])."""
    a = np.asarray(a, np.float64)
    return np.array([a.mean(), np.mean([IL_Y[k] * a[k] for k in range(4)]), -np.mean([IL_X[k] * a[k] for k in range(4)]), np.mean([IL_S[k] * a[k] for k in range(4)])])


# ---- channel matching from measured signatures
def find_channel_map(sig_a, sig_b, tol=0.25):
    """sig_*: (4, 3) body torque (roll, pitch, yaw) per unit of channel i, as MEASURED on each stack (sign and relative size). Returns the permutation q (A channel i -> B channel q[i]) and None
    if no permutation matches every channel's signed torque direction within `tol` of the larger signature on each axis. A pair with no map is infeasible, nothing is forced (PREREG section 2)."""
    a = np.asarray(sig_a, float)
    b = np.asarray(sig_b, float)
    col = np.maximum(np.abs(a).max(axis=0), np.abs(b).max(axis=0))      # per-axis scale: the yaw torque is small next to roll and pitch and must still match in sign
    for q in itertools.permutations(range(4)):
        if all(np.all(np.abs(a[i] - b[q[i]]) <= tol * col) for i in range(4)):
            return q
    return None


# ---- the canonical state record: what an adapter reads from the TARGET stack at each control step
@dataclass
class CS:
    t: float
    pos_w: np.ndarray            # m, world, z up
    vel_w: np.ndarray            # m/s, world
    quat_xyzw: np.ndarray        # body -> world
    ang_vel_b: np.ndarray        # rad/s, body
    goal_w: np.ndarray           # the scenario's active goal (S1 point, S2 random point, S4 current gate centre)
    extra: dict = field(default_factory=dict)   # scenario state the source observation needs (gate index, target time): filled by the target scenario code


def rpy_from_quat_xyzw(q):
    x, y, z, w = [float(v) for v in q]
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def rotate_world_to_body(q, v):
    """v_b = R(q)^T v_w for q = (x, y, z, w)."""
    x, y, z, w = [float(c) for c in q]
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return r.T @ np.asarray(v, float)


def il_s1_obs(cs, hover_counter, required_hover_steps, waypoint_radius=0.3):
    """The IsaacLab S1 observation (26 numbers, uav_envs/s1_waypoint/env.py `_get_observations`) as a pure function of CS plus the one counter the env keeps. Written from the env source;
    the live proof (PREREG section 3) compares it to the env's own vector along a scripted trajectory."""
    roll, pitch, yaw = rpy_from_quat_xyzw(cs.quat_xyzw)
    vb = rotate_world_to_body(cs.quat_xyzw, cs.vel_w)
    goal_rel_b = rotate_world_to_body(cs.quat_xyzw, np.asarray(cs.goal_w) - np.asarray(cs.pos_w))
    d = float(np.linalg.norm(np.asarray(cs.goal_w) - np.asarray(cs.pos_w)))
    gdir = (np.asarray(cs.goal_w) - np.asarray(cs.pos_w)) / max(d, 1e-12)
    vel_align = float(np.dot(cs.vel_w, gdir))
    hover = min(max(hover_counter / required_hover_steps, 0.0), 1.0)
    at_goal = float(d < waypoint_radius)
    tilted = float(math.sqrt(roll ** 2 + pitch ** 2) > 0.5)
    fast = float(np.linalg.norm(vb) > 2.0)
    near_floor = float(cs.pos_w[2] < 0.5)
    near_bound = float(abs(cs.pos_w[0]) > 8.0 or abs(cs.pos_w[1]) > 8.0)
    flags = [float(vel_align > 0.1), at_goal, float(hover_counter > 0), float(cs.extra.get("success", 0.0)), tilted, fast, near_floor, near_bound]
    return np.concatenate([cs.pos_w, vb, [roll, pitch, yaw], cs.ang_vel_b, goal_rel_b, [d, vel_align, hover], flags]).astype(np.float32)


# ---- the reading (PREREG section 6)
def perm_test(a, b):
    """Two-sided exact permutation test of the difference of means, as the paper's rule (if_readout.perm_test): returns (mean(a) - mean(b), p)."""
    n, m = len(a), len(b)
    pool = list(a) + list(b)
    tot = sum(pool)
    obs = sum(a) / n - sum(b) / m
    hit = cnt = 0
    for idx in itertools.combinations(range(n + m), n):
        sa = sum(pool[i] for i in idx)
        cnt += 1
        hit += abs(sa / n - (tot - sa) / m) >= abs(obs) - 1e-9
    return obs, hit / cnt


def detected(diff, p):
    return bool(p < ALPHA and abs(diff) >= MARGIN - 1e-9)


def classify(source, target):
    """Class of one (pair, scenario): the target seeds against the source-on-source seeds. DETECTED_LOWER: the policy lost score on the target."""
    diff, p = perm_test(target, source)           # target - source
    if not detected(diff, p):
        return "NOT_DETECTED", diff, p
    return ("DETECTED_HIGHER" if diff > 0 else "DETECTED_LOWER"), diff, p


def signflip_p(deltas):
    """Exact two-sided sign-flip (paired) p of the mean of per-seed target - source deltas."""
    d = np.asarray(deltas, float)
    obs = abs(d.mean())
    n = len(d)
    hit = sum(abs((np.array(s) * d).mean()) >= obs - 1e-9 for s in itertools.product((-1.0, 1.0), repeat=n))
    return hit / 2 ** n


def min_signflip_p(n):
    """The smallest p the paired sign-flip test can return at n pairs: 2 / 2^n (n = 5: 0.0625, above 0.05 -- it can never be the decision rule at five seeds)."""
    return 2.0 / 2 ** n


def what_the_rule_sees(source):
    """For a source-on-source cell: the smallest uniform loss (target = source - d on every seed, clamped at 0) the rule detects, and which all-or-nothing target patterns (k seeds at 100, the
    rest at 0) it detects. Nothing in the reading chooses a wording after a number: this is printed beside every cell."""
    src = list(source)
    uniform = None
    for d in range(1, 101):
        tgt = [max(0.0, s - d) for s in src]
        if classify(src, tgt)[0] == "DETECTED_LOWER":
            uniform = d
            break
    patterns = {}
    for k in range(0, len(src) + 1):
        tgt = [100.0] * k + [0.0] * (len(src) - k)
        patterns[k] = classify(src, tgt)[0]
    return uniform, patterns
