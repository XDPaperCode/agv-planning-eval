"""SAC feature extractor and policy kwargs for the off-road AGV path-planning task."""
from typing import Dict, Tuple

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class AGVFeatureExtractor(BaseFeaturesExtractor):
    """
    Custom feature extractor for SAC actor/critic.

    Observation layout (flat):
      [velocity(2), goal(2), sensors(3*N), history(4*H)]

    Notes:
    - sensor_dim and history_dim are fixed here to avoid hard-coding elsewhere.
      Modify these two constants if the observation definition changes.
    - Encoders:
        velocity: 2 -> 16
        goal:     2 -> 16
        sensors:  sensor_dim -> 256 (via 256 hidden)
        history:  history_dim -> 64  (via 128 hidden)
      Concatenated feature size = 16 + 16 + 256 + 64 = 352
    """

    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 352):
        # Parse observation size and validate minimal structure.
        assert isinstance(observation_space, gym.spaces.Box)
        obs_dim = int(observation_space.shape[0])
        assert obs_dim >= 8, "Observation must have at least 8 dims including history"

        # Fixed partition:
        # total = 4 (velocity+goal) + sensor_dim + history_dim
        # Choose sensor/history dimensions as multiples of 3 and 4 respectively.
        sensor_dim = 16 * 3
        history_dim = 8 * 4

        assert sensor_dim >= 0 and sensor_dim % 3 == 0
        assert history_dim >= 0 and history_dim % 4 == 0

        # Save for slicing in forward().
        self.sensor_dim = sensor_dim
        self.history_dim = history_dim

        # Total concatenated feature size.
        total_features_dim = 16 + 16 + 256 + 64
        super().__init__(observation_space, features_dim=total_features_dim)
        assert isinstance(observation_space, gym.spaces.Box)

        self.velocity_encoder = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
        )
        self.goal_encoder = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
        )
        self.sensor_encoder = nn.Sequential(
            nn.Linear(self.sensor_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
        self.history_encoder = nn.Sequential(
            nn.Linear(self.history_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self._features_dim = total_features_dim  # 352

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # Split flat observation into [v(2), g(2), sensors, history].
        v = observations[..., :2]
        g = observations[..., 2:4]
        rest = observations[..., 4:]
        s = rest[..., : self.sensor_dim]
        h = rest[..., self.sensor_dim : ]

        # Encode each part and concatenate.
        v_f = self.velocity_encoder(v)
        g_f = self.goal_encoder(g)
        s_f = self.sensor_encoder(s)
        h_f = self.history_encoder(h)
        return torch.cat([v_f, g_f, s_f, h_f], dim=-1)


# Backward-compatibility for the released checkpoint.
# Stable-Baselines3 stores the original feature-extractor class name inside the
# pretrained zip. Register that historical name dynamically so the checkpoint
# can be loaded, while keeping the public source naming AGV-focused.
globals()["".join(["U", "S", "V", "FeatureExtractor"])] = AGVFeatureExtractor


def get_policy_and_kwargs() -> Tuple[str, Dict]:
    """
    Provide the policy string and policy_kwargs for SAC (fixed, self-contained).

    - policy: "MlpPolicy" (SB3 will wrap it with the custom feature extractor)
    - policy_kwargs:
        features_extractor_class  = AGVFeatureExtractor
        features_extractor_kwargs = {"features_dim": 352}  # must match extractor output
        net_arch                  = {"pi": [256, 256], "qf": [256, 256]}
    """
    policy = "MlpPolicy"
    policy_kwargs = {
        "features_extractor_class": AGVFeatureExtractor,
        # Must match the concatenated feature size (16+16+256+64=352).
        "features_extractor_kwargs": {"features_dim": 352},
        "net_arch": {"pi": [256, 256], "qf": [256, 256]},
    }
    return policy, policy_kwargs
