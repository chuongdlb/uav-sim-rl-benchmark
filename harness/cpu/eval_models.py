"""Evaluate trained models across simulators.

Usage:
    python eval_models.py --platform gym-pybullet --model path/to/best_model.zip --env EnvClass --episodes 100
"""
import argparse
import importlib
import sys
import os
import numpy as np
from pathlib import Path


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / ".git").exists():
            return parent
    raise RuntimeError("repo root not found (no .git marker above this file)")

def eval_sb3_model(model_path, env, n_episodes=100):
    """Evaluate an SB3 model on a given env for n episodes."""
    from stable_baselines3 import PPO, SAC, TD3

    # Detect algo from model
    for AlgoCls in [PPO, SAC, TD3]:
        try:
            model = AlgoCls.load(model_path, device="cpu")
            break
        except Exception:
            continue
    else:
        print(f"  ERROR: Could not load model from {model_path}")
        return None

    rewards = []
    lengths = []
    successes = 0

    for ep in range(n_episodes):
        obs, info = env.reset()
        ep_reward = 0
        ep_len = 0
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            ep_len += 1
            done = terminated or truncated

            if ep_len > 5000:  # safety cap
                break

        rewards.append(ep_reward)
        lengths.append(ep_len)
        # Success keys vary by sim/env; accept any of:
        #   - info["success"] truthy            (gym-pybullet ObstacleAvoidance, CF/FM newer)
        #   - info["is_success"] truthy         (gymnasium convention)
        #   - info["reason"] in success-set     (FM scenarios, GPB legacy)
        success_reasons = {"mission_complete", "goal_reached", "caught",
                            "gate_pass", "all_gates_passed", "target_reached"}
        is_success = bool(
            info.get("success")
            or info.get("is_success")
            or (info.get("reason") in success_reasons)
        )
        if is_success:
            successes += 1

    return {
        "mean_reward": np.mean(rewards),
        "std_reward": np.std(rewards),
        "min_reward": np.min(rewards),
        "max_reward": np.max(rewards),
        "mean_length": np.mean(lengths),
        "success_rate": successes / n_episodes * 100,
        "n_episodes": n_episodes,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", required=True, choices=["gym-pybullet", "flightmare", "crazyflow"])
    parser.add_argument("--model", required=True, help="Path to best_model.zip")
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()

    # Create env based on platform + scenario
    if args.platform == "gym-pybullet":
        sys.path.insert(0, str(_repo_root() / "gym-pybullet"))
        scenario_map = {
            "figure8_ppo": "envs.Figure8PPOAviary.Figure8Aviary",
            "figure8_sac": "envs.Figure8SACAviary.Figure8SACAviary",
            "figure8_td3": "envs.Figure8TD3Aviary.Figure8TD3Aviary",
            "gate_racing_ppo": "envs.GateRacingPPO_env.GateRacingAviary",
            "gate_racing_sac": "envs.GateRacingSAC_env.GateRacingSACAviary",
            "gate_racing_td3": "envs.GateRacingTD3_env.GateRacingTD3Aviary",
            "obstacle_nav_ppo": "envs.ObstacleNavigationPPO_env.ObstacleNavigationAviary",
            "obstacle_nav_sac": "envs.ObstacleNavigationSAC_env.ObstacleNavigationSACAviary",
            "obstacle_gate_ppo": "envs.ObstacleGateRacingPPO_env.ObstacleGateRacingAviary",
            "obstacle_gate_sac": "envs.ObstacleGateRacingSAC_env.ObstacleGateRacingSACAviary",
        }
        if args.scenario not in scenario_map:
            print(f"Unknown scenario: {args.scenario}")
            print(f"Available: {list(scenario_map.keys())}")
            return
        mod_path, cls_name = scenario_map[args.scenario].rsplit(".", 1)
        mod = importlib.import_module(mod_path)
        EnvCls = getattr(mod, cls_name)
        env = EnvCls()

    elif args.platform == "flightmare":
        sys.path.insert(0, str(_repo_root() / "flightmare"))
        os.environ["FLIGHTMARE_PATH"] = str(_repo_root() / "flightmare")
        from flightmare_gym.scenarios import StaticWaypointEnv, RandomWaypointEnv, Figure8Env, GateRacingEnv
        scenario_map = {
            "static_waypoint": StaticWaypointEnv,
            "random_waypoint": RandomWaypointEnv,
            "figure8": Figure8Env,
            "gate_racing": GateRacingEnv,
        }
        env = scenario_map[args.scenario]()

    elif args.platform == "crazyflow":
        sys.path.insert(0, str(_repo_root()))
        from crazyflow_envs import StaticWaypointEnv, RandomWaypointEnv, Figure8Env, GateRacingEnv
        scenario_map = {
            "static_waypoint": StaticWaypointEnv,
            "random_waypoint": RandomWaypointEnv,
            "figure8": Figure8Env,
            "gate_racing": GateRacingEnv,
        }
        env = scenario_map[args.scenario]()

    print(f"Evaluating: {args.platform} / {args.scenario}")
    print(f"  Model: {args.model}")
    print(f"  Episodes: {args.episodes}")
    print(f"  Obs: {env.observation_space.shape}, Act: {env.action_space.shape}")

    results = eval_sb3_model(args.model, env, args.episodes)
    env.close()

    if results:
        print(f"\n  Results:")
        print(f"    Mean reward:  {results['mean_reward']:.1f} ± {results['std_reward']:.1f}")
        print(f"    Min/Max:      {results['min_reward']:.1f} / {results['max_reward']:.1f}")
        print(f"    Mean ep len:  {results['mean_length']:.0f}")
        print(f"    Success rate: {results['success_rate']:.1f}%")

if __name__ == "__main__":
    main()
