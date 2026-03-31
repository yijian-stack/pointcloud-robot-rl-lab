"""Train PPO on a ManiSkill task with fixed-size point-cloud observations."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO

from pc_rl_lab.envs.maniskill import make_maniskill_env
from pc_rl_lab.features import PointCloudDictFeaturesExtractor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-id", type=str, default="PickCube-v1")
    parser.add_argument("--total-timesteps", type=int, default=20_000)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--log-dir", type=Path, default=Path("runs/maniskill"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    env = make_maniskill_env(args.env_id, num_points=args.num_points)
    policy_kwargs = {
        "features_extractor_class": PointCloudDictFeaturesExtractor,
        "features_extractor_kwargs": {
            "point_hidden_dim": 128,
            "point_output_dim": 256,
            "state_hidden_dim": 128,
        },
    }

    model = PPO(
        "MultiInputPolicy",
        env,
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=str(args.log_dir),
        device=args.device,
        seed=args.seed,
        n_steps=256,
        batch_size=64,
        learning_rate=3e-4,
    )
    model.learn(total_timesteps=args.total_timesteps, progress_bar=False)
    save_path = args.checkpoint_dir / f"{args.env_id}_ppo"
    model.save(str(save_path))
    print(f"Saved checkpoint to {save_path}")


if __name__ == "__main__":
    main()

