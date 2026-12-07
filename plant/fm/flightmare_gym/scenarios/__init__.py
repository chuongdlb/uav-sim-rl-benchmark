"""Flightmare scenario environments.

Each scenario wraps :class:`FlightmareEnv` and adds task-specific
observation extensions, reward shaping, and termination conditions.
"""

from flightmare_gym.scenarios.static_waypoint import StaticWaypointEnv
from flightmare_gym.scenarios.random_waypoint import RandomWaypointEnv
from flightmare_gym.scenarios.figure8 import Figure8Env
from flightmare_gym.scenarios.gate_racing import GateRacingEnv
from flightmare_gym.scenarios.obstacle_nav import ObstacleNavEnv
from flightmare_gym.scenarios.obstacle_gate_racing import ObstacleGateRacingEnv
from flightmare_gym.scenarios.maze_navigation import MazeNavigationEnv, MazeNavigationV5Env
from flightmare_gym.scenarios.dynamic_pursuit import DynamicPursuitEnv

__all__ = [
    "StaticWaypointEnv",
    "RandomWaypointEnv",
    "Figure8Env",
    "GateRacingEnv",
    "ObstacleNavEnv",
    "ObstacleGateRacingEnv",
    "MazeNavigationEnv",
    "MazeNavigationV5Env",
    "DynamicPursuitEnv",
]
