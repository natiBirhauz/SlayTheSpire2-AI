import torch
import torch.nn as nn
from torch.distributions import Categorical
from typing import Tuple

class MaskableActorCritic(nn.Module):
    """
    Actor-Critic network with strict Action Masking for Slay the Spire 2.
    """
    def __init__(self, obs_dim: int = 211, action_dim: int = 111, hidden_dim: int = 256):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # Shared Feature Extractor with LayerNorm & Residual
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )

        # Actor (Policy) Head
        self.actor_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim)
        )

        # Critic (Value) Head
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, obs: torch.Tensor, action_mask: torch.Tensor) -> Tuple[Categorical, torch.Tensor]:
        features = self.encoder(obs)
        logits = self.actor_head(features)

        # Apply Action Masking: set invalid action logits to large negative value
        very_negative = torch.tensor(-1e9, dtype=logits.dtype, device=logits.device)
        masked_logits = torch.where(action_mask, logits, very_negative)

        dist = Categorical(logits=masked_logits)
        value = self.critic_head(features).squeeze(-1)
        return dist, value

    def get_action_and_value(self, obs: torch.Tensor, action_mask: torch.Tensor, action: torch.Tensor = None):
        dist, value = self.forward(obs, action_mask)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value
