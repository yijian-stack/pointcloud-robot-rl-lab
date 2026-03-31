from __future__ import annotations

import numpy as np

from pc_rl_lab.envs.maniskill import fixed_size_pointcloud_from_obs, flatten_nested_observation


def test_flatten_nested_observation_skips_pointcloud() -> None:
    obs = {
        "agent": {"qpos": np.array([1.0, 2.0], dtype=np.float32)},
        "extra": {"goal": np.array([3.0], dtype=np.float32)},
        "pointcloud": {"xyzw": np.zeros((2, 4), dtype=np.float32), "rgb": np.zeros((2, 3), dtype=np.uint8)},
    }
    flat = flatten_nested_observation(obs, skip_keys={"pointcloud"})
    assert flat.shape == (3,)
    assert np.allclose(flat, np.array([1.0, 2.0, 3.0], dtype=np.float32))


def test_fixed_size_pointcloud_from_obs_pads_short_cloud() -> None:
    obs = {
        "pointcloud": {
            "xyzw": np.array([[1.0, 2.0, 3.0, 1.0]], dtype=np.float32),
            "rgb": np.array([[255, 0, 0]], dtype=np.uint8),
        }
    }
    pointcloud = fixed_size_pointcloud_from_obs(obs, num_points=4)
    assert pointcloud.shape == (4, 7)
    assert np.allclose(pointcloud[0], np.array([1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 1.0], dtype=np.float32))
    assert np.allclose(pointcloud[1:], 0.0)
