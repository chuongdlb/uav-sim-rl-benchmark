"""S2 — Random Waypoint environment.

Goal: fly to a goal randomised each episode within [1.0–5.0, 1.0–5.0, 1.0–3.5] m
      relative to env origin, and hover stable for 1.0 s.
Observation (26D): identical to S1 (goal_rel computed from random target).
Action (4D): normalised thrust/moment [−1, 1]
"""

from __future__ import annotations

import torch

from isaaclab.utils import configclass

from ..s1_waypoint.env import UavWaypointEnv, UavWaypointEnvCfg


@configclass
class UavRandomWaypointEnvCfg(UavWaypointEnvCfg):
    # Override: target_pos is ignored — goal is randomised per episode
    goal_low:  tuple = (1.0, 1.0, 1.0)
    goal_high: tuple = (5.0, 5.0, 3.5)


class UavRandomWaypointEnv(UavWaypointEnv):
    """S2: goal position is re-sampled uniformly at every episode reset."""

    cfg: UavRandomWaypointEnvCfg

    def _reset_idx(self, env_ids: torch.Tensor | None):
        # Call parent to handle physics reset + logging
        super()._reset_idx(env_ids)

        # Resolve None → all envs (matches parent logic)
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        if len(env_ids) == 0:
            return

        # Randomise goal for the resetting envs (world frame = env_origin + local offset)
        low  = torch.tensor(self.cfg.goal_low,  device=self.device)
        high = torch.tensor(self.cfg.goal_high, device=self.device)
        local_goal = (
            torch.rand(len(env_ids), 3, device=self.device) * (high - low) + low
        )
        self._target_w[env_ids] = self._terrain.env_origins[env_ids] + local_goal
