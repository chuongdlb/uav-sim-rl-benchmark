#!/usr/bin/env python3
"""Harmonized-interface ablation v5 (review Major 4) — SCALE-INVARIANT reward.

History:
  v1: hardcoded TARGET for both sims -> wrong distance for gpb, too sparse for fm. Both failed.
  v2: harmonize formula over each env's OWN distance + progress -> fm hovered far (0%); gpb collapsed.
  v3/v4: ONE identical reward FORMULA over identical physical quantities {distance, altitude_error,
      tilt, speed} extracted per-simulator. Added tilt penalty + alive bonus + proximity bonuses.
      RESULT: gpb solves S1 (100% native success, R~750); fm FAILS (0%, reward stays negative,
      episode length SHRINKS over training).
  v5 (this): review + our diagnosis -> v4's `-0.3*dist` on ABSOLUTE distance is start-geometry
      dependent. fm starts at d~6.2 (vs gpb d~1.2), so -0.3*dist bleeds -1.86/step for fm and
      overwhelms the +1.0 alive bonus -> fm is incentivized to terminate early (eplen shrinks).
      FIX: operate the IDENTICAL formula on NORMALIZED distance d_hat = d/d0 (d0 = per-episode
      initial distance) and normalized altitude error alt_err/d0. This makes the per-step balance
      identical across simulators regardless of start geometry, and the total progress reward to
      goal = 5.0 for both sims. Proximity bonuses + crash penalty stay in ABSOLUTE meters because
      they encode the PHYSICAL success criterion (within 0.5 m / 0.2 m of target). tilt and speed
      stay absolute (angle / velocity magnitude are already scale-matched across sims).

  r = -0.3*d_hat + 5.0*clip(d_hat_prev - d_hat, -2, 2) - 0.3*altn - 8.0*tilt - 0.05*speed + 1.0
      + 10[d<0.5] + 5[d<0.2] - 30[crash]      where d_hat = d/d0, altn = alt_err/d0

Extraction (identical to v4, verified by validate_extract.py against each env's reported distance):
  gpb: s=env._getDroneStateVector(0); pos=s[0:3] vel=s[10:13] rpy=s[7:10]; target=env.target_waypoint
  fm : o=step-obs (raw meters); pos=o[0:3] vel=o[6:9]; eulerZYX=o[3:6]=[yaw,pitch,roll]; target=[4,4.5,3]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("LD_LIBRARY_PATH", "/usr/local/lib")
import warnings; warnings.filterwarnings("ignore")
import argparse, sys, time
from pathlib import Path
import numpy as np
import gymnasium as gym

FM_TARGET = np.array([4.0, 4.5, 3.0], dtype=np.float64)


class HarmonizedRewardV5(gym.Wrapper):
    def __init__(self, env, sim):
        super().__init__(env)
        self.sim = sim
        self._prev_dn = None
        self._d0 = None

    def _extract(self, obs):
        if self.sim == "gpb":
            s = np.asarray(self.env._getDroneStateVector(0), dtype=np.float64)
            pos, vel = s[0:3], s[10:13]
            roll, pitch = float(s[7]), float(s[8])   # state[7:10] = [roll, pitch, yaw]
            tgt = np.asarray(self.env.target_waypoint, dtype=np.float64)
        else:  # fm: raw obs in meters; eigen ZYX euler at [3:6] = [yaw, pitch, roll]
            o = np.asarray(obs, dtype=np.float64).ravel()
            pos, vel = o[0:3], o[6:9]
            pitch, roll = float(o[4]), float(o[5])
            tgt = FM_TARGET
        dist = float(np.linalg.norm(pos - tgt))
        alt_err = abs(float(pos[2] - tgt[2]))
        speed = float(np.linalg.norm(vel))
        # tilt-from-vertical = arccos(cos(pitch)cos(roll)); representation-invariant.
        tilt = float(np.arccos(np.clip(np.cos(pitch) * np.cos(roll), -1.0, 1.0)))
        return dist, alt_err, speed, tilt

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        d, *_ = self._extract(obs)
        self._d0 = max(d, 1e-3)          # per-episode initial distance -> scale normalizer
        self._prev_dn = d / self._d0     # = 1.0 at reset
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        d, alt_err, speed, tilt = self._extract(obs)
        dn = d / self._d0                # normalized distance in [0, ~1]
        altn = alt_err / self._d0        # normalized altitude error
        prog = 0.0 if self._prev_dn is None else max(-2.0, min(2.0, self._prev_dn - dn))
        self._prev_dn = dn
        # IDENTICAL formula on normalized distance -> start-geometry-invariant per-step balance.
        # Proximity bonuses + crash use ABSOLUTE d (physical success criterion).
        cr = (-0.3 * dn) + (5.0 * prog) + (-0.3 * altn) + (-8.0 * tilt) + (-0.05 * speed) \
             + 1.0 + (10.0 if d < 0.5 else 0.0) + (5.0 if d < 0.2 else 0.0)
        if (term or trunc) and d > 0.5:
            cr -= 30.0
        info["harm_distance"] = d
        info["harm_dnorm"] = dn
        info["harm_tilt"] = tilt
        return obs, cr, term, trunc, info


def make_s1(sim):
    if sim == "gpb":
        sys.path.insert(0, os.path.expanduser("~/uav/gym-pybullet"))
        from envs.WaypointHoverPPO_env import WaypointHoverAviary
        return WaypointHoverAviary()
    else:
        os.environ["FLIGHTMARE_PATH"] = os.path.expanduser("~/uav/flightmare")
        sys.path.insert(0, os.path.expanduser("~/uav/flightmare"))
        sys.path.insert(0, os.path.expanduser("~/uav/flightmare/flightlib/build"))
        from flightmare_gym.scenarios import StaticWaypointEnv
        return StaticWaypointEnv()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True, choices=["gpb", "fm"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--timesteps", type=int, default=2_000_000)
    ap.add_argument("--n_envs", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch; torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.callbacks import EvalCallback

    def mk(rank):
        def _f():
            e = HarmonizedRewardV5(make_s1(args.sim), args.sim)
            try: e.reset(seed=args.seed + rank)
            except TypeError: pass
            return e
        return _f
    venv = DummyVecEnv([mk(i) for i in range(args.n_envs)])
    eval_env = DummyVecEnv([mk(900)])
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cb = EvalCallback(eval_env, best_model_save_path=str(out / "best_eval_model"),
                      log_path=str(out), eval_freq=15_000, n_eval_episodes=10,
                      deterministic=True, verbose=0)
    model = PPO("MlpPolicy", venv, learning_rate=3e-4, n_steps=2048, batch_size=256,
                n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
                vf_coef=0.5, max_grad_norm=0.5,
                policy_kwargs=dict(net_arch=[256, 256, 128], activation_fn=torch.nn.Tanh),
                seed=args.seed, device="cpu", verbose=0)
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=cb)
    model.save(str(out / "final_model"))
    print(f"[ablation_v5 {args.sim} seed{args.seed}] done {(time.time()-t0)/3600:.2f}h -> {out}")


if __name__ == "__main__":
    main()
