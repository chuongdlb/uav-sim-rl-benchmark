"""The gpb source stack's observation as a function of a canonical state, by construction (PREREG section 3; runs in the gpb venv).

A shadow gpb env (the plant's own class, built by the harness `build_env`) is never stepped: each control step the state of the TARGET stack is written into its kinematic caches, its OWN `_computeObs()` is
read, and its OWN reward / termination code is run once so that the counters the observation uses (hover counter, gate index, step count) advance exactly as in `BaseRLAviary.step` -- observation first
(with the counters of the previous step), then reward and termination, then `episode_steps += 1` in the env's own `step`. Nothing is transcribed, so a normalisation constant cannot drift.
`check_replay` is check A of the PREREG: a real gpb rollout is replayed through the shadow and every observation is compared with the real env's.
"""
import numpy as np


def state_of(env):
    """The canonical state of a gpb env: what the adapter reads from any target (pos, quat xyzw, rpy, vel, ang_vel world, last clipped action)."""
    b = env.unwrapped
    s = np.asarray(b._getDroneStateVector(0), np.float64)
    return dict(pos=s[0:3].copy(), quat=s[3:7].copy(), rpy=s[7:10].copy(), vel=s[10:13].copy(), ang_v=s[13:16].copy(), last_rpm=s[16:20].copy())


def inject(shadow, st):
    b = shadow.unwrapped
    b.pos[0] = st["pos"]; b.quat[0] = st["quat"]; b.rpy[0] = st["rpy"]; b.vel[0] = st["vel"]; b.ang_v[0] = st["ang_v"]
    b.last_clipped_action[0] = st["last_rpm"]


def shadow_obs(shadow, st, action):
    """Observation of the source env for the state `st` reached after applying `action`, then the env's own bookkeeping, in the order of the real control step: the env's `_preprocessAction(action)`
    (in the v6 envs this is where S4 counts `episode_steps`, and it yields the rotor speeds the observation reports as the last action), then the observation, then reward / termination /
    truncation, then the `episode_steps += 1` that S1 and S2 keep in their own `step` (detected: done only when `_preprocessAction` did not already count)."""
    b = shadow.unwrapped
    has_ep = hasattr(b, "episode_steps")
    e0 = b.episode_steps if has_ep else 0
    rpm = np.asarray(b._preprocessAction(np.asarray(action, np.float32).reshape(1, -1)), np.float64).reshape(-1)[:4]
    counted = (b.episode_steps != e0) if has_ep else True
    st = dict(st, last_rpm=rpm)
    inject(shadow, st)
    obs = np.asarray(b._computeObs(), np.float32).copy()
    b._computeReward()
    b._computeTerminated()
    b._computeTruncated()
    if not counted:
        b.episode_steps += 1
    if not has_ep:                  # S3 (Figure8Aviary) keeps time in BaseAviary.step_counter, which BaseAviary.step advances AFTER the observation, reward and termination of the control step
        b.step_counter += b.PYB_STEPS_PER_CTRL
    return obs


def check_replay(real, shadow, policy, steps=200, seed=900):
    """Roll `real` with `policy` (obs -> action) and feed every state to the shadow; returns the largest absolute observation difference and the number of steps compared."""
    obs, _ = real.reset(seed=seed)
    shadow.reset(seed=seed)
    worst, n = 0.0, 0
    # the first observation is the reset one: the shadow reset the same way, then is overwritten with the real state
    st = state_of(real)
    inject(shadow, st)
    o0 = np.asarray(shadow.unwrapped._computeObs(), np.float32)
    worst = max(worst, float(np.max(np.abs(o0 - np.asarray(obs, np.float32)))))
    for _ in range(steps):
        a = policy(obs)
        obs, r, term, trunc, info = real.step(a)
        st = state_of(real)
        so = shadow_obs(shadow, st, a)
        worst = max(worst, float(np.max(np.abs(so - np.asarray(obs, np.float32)))))
        n += 1
        if term or trunc:
            break
    return worst, n
