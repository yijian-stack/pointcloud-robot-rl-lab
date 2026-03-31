from __future__ import annotations

import numpy as np

from pc_rl_lab.envs.mock_pointcloud_reach import MockPointCloudReachEnv, distance_to_goal


def test_mock_env_observation_shapes() -> None:
    env = MockPointCloudReachEnv(num_points=96)
    obs, info = env.reset(seed=123)
    assert obs["state"].shape == (7,)
    assert obs["pointcloud"].shape == (96, 7)
    assert "distance" in info


def test_mock_env_step_contract() -> None:
    env = MockPointCloudReachEnv(num_points=64)
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(np.zeros(3, dtype=np.float32))
    assert obs["state"].dtype == np.float32
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "success" in info


def test_distance_helper() -> None:
    assert distance_to_goal(np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])) == 1.0

