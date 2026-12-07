"""CrazyFlow scenario environments for RL drone control."""

from .base_env import CrazyFlowBaseEnv
from .static_waypoint import StaticWaypointEnv, StaticWaypointVecEnv
from .random_waypoint import RandomWaypointEnv, RandomWaypointVecEnv
from .figure8 import Figure8Env, Figure8VecEnv
from .gate_racing import GateRacingEnv, GateRacingVecEnv
from .obstacle_nav import ObstacleNavEnv, ObstacleNavVecEnv
from .obstacle_gate_racing import ObstacleGateRacingEnv, ObstacleGateRacingVecEnv
from .maze_navigation import MazeNavigationEnv, MazeNavigationVecEnv
from .dynamic_pursuit import DynamicPursuitEnv, DynamicPursuitVecEnv
from .vec_env import CrazyFlowVecEnv

__all__ = [
    # Single-env (Gymnasium)
    "CrazyFlowBaseEnv",
    "StaticWaypointEnv",
    "RandomWaypointEnv",
    "Figure8Env",
    "GateRacingEnv",
    "ObstacleNavEnv",
    "ObstacleGateRacingEnv",
    "MazeNavigationEnv",
    "DynamicPursuitEnv",
    # Vectorized (SB3 VecEnv)
    "CrazyFlowVecEnv",
    "StaticWaypointVecEnv",
    "RandomWaypointVecEnv",
    "Figure8VecEnv",
    "GateRacingVecEnv",
    "ObstacleNavVecEnv",
    "ObstacleGateRacingVecEnv",
    "MazeNavigationVecEnv",
    "DynamicPursuitVecEnv",
]
