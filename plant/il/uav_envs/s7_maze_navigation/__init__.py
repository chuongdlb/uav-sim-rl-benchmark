"""S7 — 3D Maze Navigation environment registration."""
import gymnasium as gym
from . import agents

gym.register(
    id="Isaac-Uav-S7-MazeNavigation-v0",
    entry_point=f"{__name__}.env:UavMazeNavigationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env:UavMazeNavigationEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
        "skrl_sac_cfg_entry_point": f"{agents.__name__}:skrl_sac_cfg.yaml",
        "skrl_td3_cfg_entry_point": f"{agents.__name__}:skrl_td3_cfg.yaml",
    },
)
