from __future__ import annotations

import torch

from pc_rl_lab.encoders import PointNetEncoder
from pc_rl_lab.envs.mock_pointcloud_reach import MockPointCloudReachEnv
from pc_rl_lab.features import PointCloudDictFeaturesExtractor


def test_pointnet_output_shape() -> None:
    encoder = PointNetEncoder(input_dim=7, hidden_dim=32, output_dim=64)
    pointcloud = torch.randn(4, 128, 7)
    output = encoder(pointcloud)
    assert output.shape == (4, 64)


def test_sb3_feature_extractor_shape() -> None:
    env = MockPointCloudReachEnv(num_points=32)
    extractor = PointCloudDictFeaturesExtractor(env.observation_space, point_output_dim=32, state_hidden_dim=16)
    batch = {
        "state": torch.randn(3, 7),
        "pointcloud": torch.randn(3, 32, 7),
    }
    features = extractor(batch)
    assert features.shape == (3, 48)

