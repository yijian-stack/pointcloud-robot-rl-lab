"""Point cloud encoders."""

from __future__ import annotations

import torch
from torch import nn


class PointNetEncoder(nn.Module):
    """A compact PointNet-style encoder for fixed-size point clouds."""

    def __init__(
        self,
        input_dim: int = 7,
        hidden_dim: int = 128,
        output_dim: int = 256,
    ) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.point_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
        )

    def forward(self, pointcloud: torch.Tensor) -> torch.Tensor:
        if pointcloud.ndim != 3:
            raise ValueError(
                f"Expected pointcloud shape [batch, num_points, channels], got {tuple(pointcloud.shape)}"
            )
        point_features = self.point_mlp(pointcloud)
        return point_features.max(dim=1).values

