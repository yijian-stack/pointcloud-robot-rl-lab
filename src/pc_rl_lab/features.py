"""Stable-Baselines3 feature extractors."""

from __future__ import annotations

from typing import cast

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from pc_rl_lab.encoders import PointNetEncoder


class PointCloudDictFeaturesExtractor(BaseFeaturesExtractor):
    """Extract features from a dict observation with `state` and `pointcloud` keys."""

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        point_hidden_dim: int = 128,
        point_output_dim: int = 256,
        state_hidden_dim: int = 128,
    ) -> None:
        state_space = cast(gym.spaces.Box, observation_space["state"])
        pointcloud_space = cast(gym.spaces.Box, observation_space["pointcloud"])

        self.state_dim = int(np.prod(state_space.shape))
        self.point_dim = pointcloud_space.shape[-1]
        features_dim = point_output_dim + state_hidden_dim

        super().__init__(observation_space, features_dim=features_dim)

        self.state_encoder = nn.Sequential(
            nn.Linear(self.state_dim, state_hidden_dim),
            nn.ReLU(),
            nn.Linear(state_hidden_dim, state_hidden_dim),
            nn.ReLU(),
        )
        self.point_encoder = PointNetEncoder(
            input_dim=self.point_dim,
            hidden_dim=point_hidden_dim,
            output_dim=point_output_dim,
        )

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        state = observations["state"].float().reshape(observations["state"].shape[0], -1)
        pointcloud = observations["pointcloud"].float()

        state_features = self.state_encoder(state)
        point_features = self.point_encoder(pointcloud)
        return torch.cat([state_features, point_features], dim=1)

