"""Helpers for adapting ManiSkill point-cloud observations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import gymnasium as gym
import numpy as np


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value)


def flatten_nested_observation(obs: Mapping[str, Any], skip_keys: set[str] | None = None) -> np.ndarray:
    """Flatten a nested observation tree into a single float32 state vector."""

    skip_keys = skip_keys or set()
    flat_parts: list[np.ndarray] = []
    for key, value in obs.items():
        if key in skip_keys:
            continue
        if isinstance(value, Mapping):
            nested = flatten_nested_observation(value, skip_keys=skip_keys)
            if nested.size:
                flat_parts.append(nested)
            continue
        arr = _to_numpy(value).astype(np.float32).reshape(-1)
        if arr.size:
            flat_parts.append(arr)
    if not flat_parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(flat_parts, axis=0).astype(np.float32)


def infer_flat_dim(space: gym.Space, skip_keys: set[str] | None = None) -> int:
    """Infer the flattened size of a nested Gymnasium observation space."""

    skip_keys = skip_keys or set()
    if isinstance(space, gym.spaces.Dict):
        return sum(
            infer_flat_dim(subspace, skip_keys=skip_keys)
            for key, subspace in space.spaces.items()
            if key not in skip_keys
        )
    if isinstance(space, gym.spaces.Box):
        return int(np.prod(space.shape))
    raise TypeError(f"Unsupported space type for flattening: {type(space)!r}")


def fixed_size_pointcloud_from_obs(obs: Mapping[str, Any], num_points: int) -> np.ndarray:
    """Convert ManiSkill pointcloud observation dict to `[num_points, 7]` float32 features."""

    pointcloud = obs["pointcloud"]
    xyzw = _to_numpy(pointcloud["xyzw"]).astype(np.float32)
    rgb = _to_numpy(pointcloud["rgb"]).astype(np.float32) / 255.0

    xyz = xyzw[:, :3]
    valid = xyzw[:, 3:4]
    features = np.concatenate([xyz, rgb, valid], axis=1).astype(np.float32)

    if len(features) >= num_points:
        indices = np.linspace(0, len(features) - 1, num_points, dtype=np.int64)
        return features[indices]

    padded = np.zeros((num_points, features.shape[1]), dtype=np.float32)
    padded[: len(features)] = features
    return padded


class ManiSkillPointCloudWrapper(gym.ObservationWrapper):
    """Wrap ManiSkill observations into a compact dict for SB3."""

    def __init__(self, env: gym.Env, num_points: int = 512) -> None:
        super().__init__(env)
        self.num_points = num_points
        state_dim = infer_flat_dim(env.observation_space, skip_keys={"pointcloud", "sensor_data", "sensor_param"})
        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Box(low=-np.inf, high=np.inf, shape=(state_dim,), dtype=np.float32),
                "pointcloud": gym.spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(num_points, 7),
                    dtype=np.float32,
                ),
            }
        )

    def observation(self, observation: Mapping[str, Any]) -> dict[str, np.ndarray]:
        state = flatten_nested_observation(
            observation,
            skip_keys={"pointcloud", "sensor_data", "sensor_param"},
        )
        pointcloud = fixed_size_pointcloud_from_obs(observation, num_points=self.num_points)
        return {"state": state, "pointcloud": pointcloud}


def make_maniskill_env(
    env_id: str,
    *,
    num_points: int = 512,
    render_mode: str | None = None,
    **kwargs: Any,
) -> gym.Env:
    """Create a ManiSkill env and adapt its observations for SB3."""

    try:
        import mani_skill.envs  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "ManiSkill is not installed. Run `python -m pip install -e .[maniskill]` first."
        ) from exc

    env = gym.make(env_id, obs_mode="pointcloud", render_mode=render_mode, **kwargs)
    return ManiSkillPointCloudWrapper(env, num_points=num_points)

