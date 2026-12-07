"""The per-scenario table of the native-scale IsaacLab PPO retrain (IL_S6_DEPTH_PLAN.md section 29). Standard library ONLY, so the speed cell, the series, the
checks, the report and the tests all read the SAME numbers. Each entry is what the canonical IL PPO cell of that scenario is (read from its eval payload
and from resultsV3/per_seed.csv and resultsV3/arms/course_f800_ppo/per_seed.csv; test_scenario_table.py compares them whenever those files are present)
and what the native S arm trains: the task, the reward mode, the course flags for the course scenarios, the contract hash of the stamp, the headline
metric of the evaluation, the canonical observation width (the S-2 stand-in env), and the training env_overrides."""

PPO_COLUMN = ("S1", "S2", "S3", "S4", "S5", "S7", "S8")      # S6 is not retrained: phase 1's nat_S_s1..s5 are its cells (29.1)
COURSE_FLAGS = ("--course_K_P", "80", "--course_F", "800")
COURSE_GIVEN = {"K_P": 80.0, "F": 800.0}                                                       # what the launcher gives (vision_consts.COURSE_PARAMS)
COURSE_PARAMS = {"K_P": 80.0, "G": 200.0, "C": 500.0, "c_rem": 1.0, "F": 800.0}               # il_course_arm.course_params_resolved(COURSE_GIVEN)

SCENARIOS = {
    "S1": dict(task="Isaac-Uav-S1-Waypoint-v0", reward_mode="dnorm", hash="c333949222059afd", headline="reach_success_rate", obs_dim=26, env_overrides={}),
    "S2": dict(task="Isaac-Uav-S2-RandomWaypoint-v0", reward_mode="dnorm", hash="c674aab2183f16ca", headline="reach_success_rate", obs_dim=26, env_overrides={}),
    "S3": dict(task="Isaac-Uav-S3-Figure8-v0", reward_mode="absclip", hash="d49ef82cf8762ecf", headline="track_success_rate_gated", obs_dim=24, env_overrides={}),
    "S4": dict(task="Isaac-Uav-S4-GateRacing-v0", reward_mode="course", hash="0b0acb1a3a5098b9", headline="completion_rate", obs_dim=36, env_overrides={}),
    "S5": dict(task="Isaac-Uav-S5-ObstacleNav-v0", reward_mode="dnorm", hash="c3c24df176d7011d", headline="reach_success_rate", obs_dim=40, env_overrides={}),
    "S6": dict(task="Isaac-Uav-S6-ObstacleGateRacing-v0", reward_mode="course", hash="010e2dd21b6d1cc7", headline="completion_rate", obs_dim=48,
               env_overrides={"num_obstacles": 15}),
    "S7": dict(task="Isaac-Uav-S7-MazeNavigation-v0", reward_mode="course", hash="2f3d1660a997c069", headline="completion_rate", obs_dim=50, env_overrides={}),
    "S8": dict(task="Isaac-Uav-S8-DynamicPursuit-v0", reward_mode="absclip", hash="8d3ee729a7edc893", headline="catch_success_rate", obs_dim=55, env_overrides={}),
}


# S7 is reported contact-free (plan 29, the auditor's item 4): the headline is the latched evaluator's completion_rate_nocontact, not eval_vision's completion_rate
NC_HEADLINES = {"S7": "completion_rate_nocontact"}


def entry(scenario):
    if scenario not in SCENARIOS:
        raise KeyError(f"unknown scenario {scenario!r}")
    return SCENARIOS[scenario]


def reward_flags(scenario):
    """The trainer's reward arguments for the scenario: ['--reward_mode', MODE] plus the course flags for a course scenario."""
    e = entry(scenario)
    return ["--reward_mode", e["reward_mode"]] + (list(COURSE_FLAGS) if e["reward_mode"] == "course" else [])


def unit_prefix(scenario):
    """nat_S5, ...: the series names its units nat_S5_s1 ... (the S6 units keep nat_S_s1 ...)."""
    if scenario not in PPO_COLUMN:
        raise KeyError(f"{scenario!r} is not in the retrained column {PPO_COLUMN}")
    return f"nat_{scenario}"
