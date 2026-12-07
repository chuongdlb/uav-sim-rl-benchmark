"""Gymnasium wrapper around Flightmare's C++ QuadrotorEnv_v1.

The C++ backend (flightgym) already supports vectorized environments
natively. This wrapper exposes a single-env Gymnasium interface by
setting num_envs=1 internally, and also provides a helper for SB3
vectorized training that delegates to the C++ vectorization directly.
"""

from __future__ import annotations

import io
import os
from typing import Any, Optional

import gymnasium
import numpy as np
from gymnasium import spaces
from ruamel.yaml import YAML

from flightgym import QuadrotorEnv_v1

from .v6_actuation import v6_fm_action


class FlightmareEnv(gymnasium.Env):
    """Gymnasium Env wrapping Flightmare QuadrotorEnv_v1.

    Parameters
    ----------
    num_envs : int
        Number of parallel environments handled by the C++ backend.
        Default is 1 for standard single-env Gymnasium usage.
    render_mode : str or None
        Not used (Flightmare rendering requires Unity). Kept for
        Gymnasium API compatibility.
    cfg_overrides : dict or None
        Optional dictionary of overrides merged into the vec_env.yaml
        config before creating the C++ environment.
    """

    metadata = {"render_modes": []}

    # THE single control period for every Flightmare scenario. It used to be redeclared as 0.02 in
    # each of the eight scenario files, which is how CrazyFlow ended up running a task clock 4.17%
    # off its physics for the whole reported campaign. Here it is declared once and CHECKED against
    # the value the C++ backend actually loads (see _assert_sim_dt), so the two can no longer drift.
    # The C++ side substeps internally at 2.5 ms (IntegratorRK4), so 30 Hz is the CONTROL rate; the
    # physics stays at 400 Hz.
    SIM_DT = 1.0 / 30.0

    # Harmonised tilt kill-switch (2026-09-12). Flightmare shipped with none at all, so a tumbling
    # drone flew the full episode here while the same tumble ended it on every other stack.
    # Harmonised at 1.2 rad. FM_MAX_TILT_OVERRIDE exists ONLY for the Stage-5 diagnostic that asks
    # whether the tilt cliff is what stops this stack learning; it is unset in every campaign run,
    # and any payload produced with it set carries a non-harmonised limit and must not be folded.
    MAX_TILT = float(os.environ.get("FM_MAX_TILT_OVERRIDE", 1.2))

    @staticmethod
    def tilt_from_obs(obs) -> float:
        """Angle between body z and world z, from the observation's euler triple.

        NOT |roll| or |pitch|: the C++ builds obs[3:6] with Eigen's `eulerAngles(2, 1, 0)` and those
        branches flip -- a drone 0.08 rad from level reports (3.1416, 3.1416, 3.0848). This identity
        is acos(R[2,2]) = acos(cos(pitch) * cos(roll)); cos is even and the flips come in pairs that
        leave the product intact. Checked against an independently integrated body rate.
        """
        return float(np.arccos(np.clip(np.cos(obs[4]) * np.cos(obs[5]), -1.0, 1.0)))

    def __init__(
        self,
        num_envs: int = 1,
        render_mode: Optional[str] = None,
        cfg_overrides: Optional[dict] = None,
    ) -> None:
        super().__init__()

        self.render_mode = render_mode
        self._num_envs = num_envs

        # ---- Load and patch YAML config ----
        # C++ side appends "/flightlib/configs/..." to $FLIGHTMARE_PATH when
        # constructing QuadrotorEnv / VecEnv internally. If the caller points
        # the env var at the flightlib/ subdir, resolution becomes
        # ".../flightlib/flightlib/configs/...". Normalize to the parent.
        flightmare_path = os.environ.get(
            "FLIGHTMARE_PATH",
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        )
        flightmare_path = os.path.abspath(flightmare_path).rstrip("/")
        if flightmare_path.endswith("/flightlib"):
            flightmare_path = flightmare_path[: -len("/flightlib")]
        os.environ["FLIGHTMARE_PATH"] = flightmare_path
        cfg_path = os.path.join(flightmare_path, "flightlib", "configs", "vec_env.yaml")
        if not os.path.exists(cfg_path):
            cfg_path = os.path.join(flightmare_path, "configs", "vec_env.yaml")
        yaml = YAML()
        with open(cfg_path, "r") as f:
            cfg = yaml.load(f)

        cfg["env"]["num_envs"] = num_envs
        cfg["env"]["num_threads"] = min(num_envs, 4)
        cfg["env"]["render"] = "no"

        if cfg_overrides is not None:
            for key, value in cfg_overrides.items():
                if key in cfg["env"]:
                    cfg["env"][key] = value

        stream = io.StringIO()
        yaml.dump(cfg, stream)
        cfg_str = stream.getvalue()

        self._assert_sim_dt(flightmare_path)

        # ---- Create C++ environment ----
        self._env = QuadrotorEnv_v1(cfg_str, False)

        self._obs_dim = self._env.getObsDim()
        self._act_dim = self._env.getActDim()
        extra_names = self._env.getExtraInfoNames()
        self._num_extra = len(extra_names)

        # ---- Pre-allocate numpy buffers (shared with C++) ----
        self._obs_buf = np.zeros(
            (self._num_envs, self._obs_dim), dtype=np.float32
        )
        self._reward_buf = np.zeros(self._num_envs, dtype=np.float32)
        self._done_buf = np.zeros(self._num_envs, dtype=np.bool_)
        self._extra_buf = np.zeros(
            (self._num_envs, max(self._num_extra, 1)), dtype=np.float32
        )

        # ---- Gymnasium spaces ----
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self._obs_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self._act_dim,),
            dtype=np.float32,
        )

    @classmethod
    def _assert_sim_dt(cls, flightmare_path: str) -> None:
        """Fail loudly if Python's control period disagrees with the C++ backend's."""
        qcfg = os.path.join(flightmare_path, "flightlib", "configs", "quadrotor_env.yaml")
        with open(qcfg, "r") as f:
            cpp_dt = float(YAML().load(f)["quadrotor_env"]["sim_dt"])
        if abs(cpp_dt - cls.SIM_DT) > 1e-9:
            raise RuntimeError(
                f"control period mismatch: {qcfg} says sim_dt={cpp_dt!r} but "
                f"{cls.__name__}.SIM_DT is {cls.SIM_DT!r}. Every episode-length, hover-time and "
                f"target-motion computation in the scenario wrappers uses SIM_DT, so a mismatch "
                f"silently runs the task clock at the wrong rate."
            )

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    # No stabilisation burst in v6. The C++ reset already spawns calm and upright near (0, 0, 0.5)
    # (quadrotor_env.cpp:53-71) -- the 20-step 0.3-thrust burst that used to run here was written
    # against an older reset that spawned at z~5 m tumbling, and it survived the fix. It cost the
    # agent its first 0.4 s and is the measured cause of Flightmare's implausible S1/S2 hover scores.

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset and stabilise the drone before handing control to the agent."""
        super().reset(seed=seed)
        # v6: the C++ reset jitters position by +/-0.1 m from `random_gen_`. Seed it when the caller
        # gives a seed, so a seeded evaluation is reproducible; leave it advancing otherwise, so
        # training still sees a fresh initial condition every episode. Before v6 this generator was
        # seeded from OS entropy and `setSeed` only touched C's rand(), so neither was true.
        if seed is not None:
            self._env.setSeed(int(seed))
        self._env.reset(self._obs_buf)
        return self._obs_buf[0].copy(), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Take one step with the given action.

        Parameters
        ----------
        action : np.ndarray
            Action array of shape ``(act_dim,)`` with values in [-1, 1].

        Returns
        -------
        obs, reward, terminated, truncated, info
        """
        # v6: mode-scale the normalised action into the common thrust band before handing it to
        # the C++ affine map. Without this, Flightmare's native band is T/W [0, 3] -- a policy that
        # can cut thrust to zero and pull 3 g where gym-pybullet could reach 1.2 g.
        action = np.asarray(action, dtype=np.float32)
        if action.ndim == 1:
            action_expanded = np.tile(v6_fm_action(action), (self._num_envs, 1))
        else:
            action_expanded = np.stack([v6_fm_action(a) for a in action])

        self._env.step(
            action_expanded,
            self._obs_buf,
            self._reward_buf,
            self._done_buf,
            self._extra_buf,
        )

        obs = self._obs_buf[0].copy()
        reward = float(self._reward_buf[0])
        # The C++ terminal is disabled outright in v6 (quadrotor_env.cpp). It used to fire on
        # z < 0.02 and reset the env INSIDE the same step, overwriting the observation with a fresh
        # spawn -- so a crash reached Python looking like normal flight and the episode ran on.
        # Termination belongs to the scenario wrappers (Z_MIN = 0.05).
        terminated = False
        truncated = False
        info: dict[str, Any] = {
            "cpp_done": bool(self._done_buf[0]),
        }

        return obs, reward, terminated, truncated, info

    def render(self) -> None:
        """Rendering requires Unity and is not supported in headless mode."""
        pass

    def close(self) -> None:
        """Clean up the C++ environment."""
        if hasattr(self, "_env") and self._env is not None:
            self._env.close()
            self._env = None

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    @property
    def obs_dim(self) -> int:
        return self._obs_dim

    @property
    def act_dim(self) -> int:
        return self._act_dim

    @property
    def num_envs(self) -> int:
        return self._num_envs


def make_flightmare_vec_env(
    num_envs: int = 10,
    cfg_overrides: Optional[dict] = None,
) -> FlightmareEnv:
    """Create a FlightmareEnv that uses C++ native vectorization.

    This returns a single FlightmareEnv instance whose C++ backend
    runs ``num_envs`` environments in parallel. For SB3 compatibility,
    the step/reset methods still return single-env outputs (env index 0).

    For full vectorized access, use the returned object's internal
    buffers (``env._obs_buf``, etc.) directly.

    Parameters
    ----------
    num_envs : int
        Number of parallel environments in the C++ backend.
    cfg_overrides : dict or None
        Extra config overrides.

    Returns
    -------
    FlightmareEnv
        A wrapper instance backed by ``num_envs`` C++ environments.
    """
    return FlightmareEnv(num_envs=num_envs, cfg_overrides=cfg_overrides)
