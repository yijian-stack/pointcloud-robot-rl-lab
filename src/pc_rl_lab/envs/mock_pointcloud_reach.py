"""A lightweight point-cloud RL environment for local smoke tests."""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np


class MockPointCloudReachEnv(gym.Env):
    """Reach a random 3D target using a simple point-cloud observation."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        num_points: int = 128,
        max_steps: int = 60,
        action_scale: float = 0.075,
        workspace_limit: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_points = num_points
        self.max_steps = max_steps
        self.action_scale = action_scale
        self.workspace_limit = workspace_limit
        self.success_threshold = 0.08

        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Box(low=-np.inf, high=np.inf, shape=(7,), dtype=np.float32),
                "pointcloud": gym.spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(num_points, 7),
                    dtype=np.float32,
                ),
            }
        )

        self._agent_pos = np.zeros(3, dtype=np.float32)
        self._goal_pos = np.zeros(3, dtype=np.float32)
        self._step_count = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[dict[str, np.ndarray], dict]:
        super().reset(seed=seed)
        del options
        self._step_count = 0
        self._agent_pos = self.np_random.uniform(-0.6, 0.6, size=3).astype(np.float32)
        self._goal_pos = self.np_random.uniform(-0.6, 0.6, size=3).astype(np.float32)
        return self._get_obs(), {"distance": self._distance_to_goal()}

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict]:
        action = np.asarray(action, dtype=np.float32)
        clipped_action = np.clip(action, self.action_space.low, self.action_space.high)
        self._agent_pos = np.clip(
            self._agent_pos + clipped_action * self.action_scale,
            -self.workspace_limit,
            self.workspace_limit,
        )
        self._step_count += 1

        distance = self._distance_to_goal()
        success = bool(distance < self.success_threshold)
        terminated = success
        truncated = self._step_count >= self.max_steps and not success
        reward = -distance - 0.01
        if success:
            reward += 5.0

        info = {
            "distance": distance,
            "success": success,
            "step_count": self._step_count,
        }
        return self._get_obs(), float(reward), terminated, truncated, info

    def _distance_to_goal(self) -> float:
        return float(np.linalg.norm(self._goal_pos - self._agent_pos))

    def _get_obs(self) -> dict[str, np.ndarray]:
        progress = np.array([self._step_count / max(self.max_steps, 1)], dtype=np.float32)
        state = np.concatenate([self._agent_pos, self._goal_pos, progress]).astype(np.float32)
        pointcloud = self._make_pointcloud()
        return {"state": state, "pointcloud": pointcloud}

    def _make_pointcloud(self) -> np.ndarray:
        background_count = self.num_points // 2
        target_count = self.num_points // 4
        agent_count = self.num_points - background_count - target_count

        background_xyz = self.np_random.uniform(
            -self.workspace_limit,
            self.workspace_limit,
            size=(background_count, 3),
        )
        background_rgb = np.tile(np.array([[0.4, 0.4, 0.45]], dtype=np.float32), (background_count, 1))

        target_xyz = self._cluster_points(self._goal_pos, target_count, radius=0.06)
        target_rgb = np.tile(np.array([[1.0, 0.15, 0.15]], dtype=np.float32), (target_count, 1))

        agent_xyz = self._cluster_points(self._agent_pos, agent_count, radius=0.04)
        agent_rgb = np.tile(np.array([[0.15, 0.85, 0.3]], dtype=np.float32), (agent_count, 1))

        xyz = np.concatenate([background_xyz, target_xyz, agent_xyz], axis=0).astype(np.float32)
        rgb = np.concatenate([background_rgb, target_rgb, agent_rgb], axis=0).astype(np.float32)
        valid = np.ones((self.num_points, 1), dtype=np.float32)
        pointcloud = np.concatenate([xyz, rgb, valid], axis=1)
        return pointcloud.astype(np.float32)

    def _cluster_points(self, center: np.ndarray, count: int, radius: float) -> np.ndarray:
        directions = self.np_random.normal(size=(count, 3)).astype(np.float32)
        norms = np.linalg.norm(directions, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-6)
        unit = directions / norms
        scales = self.np_random.uniform(0.0, radius, size=(count, 1)).astype(np.float32)
        return (center[None, :] + unit * scales).astype(np.float32)

    def render(self) -> None:
        return None

    def close(self) -> None:
        return None


def distance_to_goal(agent_pos: np.ndarray, goal_pos: np.ndarray) -> float:
    """Convenience helper for simple debugging and tests."""

    return math.dist(agent_pos.tolist(), goal_pos.tolist())

