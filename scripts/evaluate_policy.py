"""Evaluate a saved PPO checkpoint on the mock or ManiSkill backend."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO

from pc_rl_lab.envs.maniskill import make_maniskill_env
from pc_rl_lab.envs.mock_pointcloud_reach import MockPointCloudReachEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["mock", "maniskill"], default="mock")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--env-id", type=str, default="PickCube-v1")
    parser.add_argument("--num-points", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.backend == "mock":
        env = MockPointCloudReachEnv(num_points=args.num_points)
    else:
        env = make_maniskill_env(args.env_id, num_points=args.num_points)

    model = PPO.load(str(args.model_path))
    returns: list[float] = []
    successes = 0

    for episode_idx in range(args.episodes):
        obs, _ = env.reset(seed=episode_idx)
        done = False
        truncated = False
        episode_return = 0.0
        last_info: dict = {}
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, last_info = env.step(action)
            episode_return += float(reward)
        successes += int(bool(last_info.get("success", False)))
        returns.append(episode_return)

    avg_return = sum(returns) / len(returns)
    success_rate = successes / max(len(returns), 1)
    print(f"Average return: {avg_return:.3f}")
    print(f"Success rate: {success_rate:.2%}")


if __name__ == "__main__":
    main()

