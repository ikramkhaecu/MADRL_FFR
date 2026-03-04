"""
Neural Network Architectures for MARL Agents.

Includes:
- MLP-based Actor-Critic
- GRU-based Actor-Critic (for temporal modeling)
- LSTM-based Actor-Critic (for temporal modeling)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from typing import Tuple, Optional, List
import numpy as np


def init_weights(m: nn.Module, gain: float = 1.0):
    """Initialize network weights using orthogonal initialization."""
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=gain)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, (nn.GRU, nn.LSTM)):
        for name, param in m.named_parameters():
            if 'weight' in name:
                nn.init.orthogonal_(param, gain=gain)
            elif 'bias' in name:
                nn.init.constant_(param, 0)


class ActorNetwork(nn.Module):
    """
    Actor network for continuous action spaces.

    Outputs mean and log_std for Gaussian policy.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: List[int] = [256, 256],
        activation: str = 'relu',
        log_std_min: float = -20,
        log_std_max: float = 2
    ):
        super().__init__()

        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        # Build MLP layers
        layers = []
        input_dim = obs_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            if activation == 'relu':
                layers.append(nn.ReLU())
            elif activation == 'tanh':
                layers.append(nn.Tanh())
            input_dim = hidden_dim

        self.mlp = nn.Sequential(*layers)

        # Output heads
        self.mean_head = nn.Linear(hidden_dims[-1], action_dim)
        self.log_std_head = nn.Linear(hidden_dims[-1], action_dim)

        # Initialize weights
        self.apply(lambda m: init_weights(m, gain=np.sqrt(2)))
        init_weights(self.mean_head, gain=0.01)
        init_weights(self.log_std_head, gain=0.01)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning mean and log_std."""
        features = self.mlp(obs)
        mean = self.mean_head(features)
        log_std = self.log_std_head(features)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        return mean, log_std

    def get_action(
        self,
        obs: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample action from policy."""
        mean, log_std = self.forward(obs)
        std = log_std.exp()

        if deterministic:
            action = mean
        else:
            dist = Normal(mean, std)
            action = dist.rsample()

        # Log probability
        log_prob = Normal(mean, std).log_prob(action).sum(dim=-1, keepdim=True)

        # Tanh squashing
        action = torch.tanh(action)

        return action, log_prob


class CriticNetwork(nn.Module):
    """
    Critic network for value estimation.

    Can be used for state value V(s) or centralized value V(s, a_all).
    """

    def __init__(
        self,
        obs_dim: int,
        hidden_dims: List[int] = [256, 256],
        activation: str = 'relu',
        centralized: bool = False,
        n_agents: int = 1,
        action_dim: int = 0
    ):
        super().__init__()

        self.centralized = centralized

        # Input dimension
        if centralized:
            input_dim = obs_dim * n_agents + action_dim * n_agents
        else:
            input_dim = obs_dim

        # Build MLP layers
        layers = []
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            if activation == 'relu':
                layers.append(nn.ReLU())
            elif activation == 'tanh':
                layers.append(nn.Tanh())
            input_dim = hidden_dim

        self.mlp = nn.Sequential(*layers)
        self.value_head = nn.Linear(hidden_dims[-1], 1)

        # Initialize weights
        self.apply(lambda m: init_weights(m, gain=np.sqrt(2)))
        init_weights(self.value_head, gain=1.0)

    def forward(self, obs: torch.Tensor, actions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass returning value estimate."""
        if self.centralized and actions is not None:
            x = torch.cat([obs, actions], dim=-1)
        else:
            x = obs

        features = self.mlp(x)
        value = self.value_head(features)
        return value


class ActorCriticNetwork(nn.Module):
    """
    Combined Actor-Critic network with shared feature extraction.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: List[int] = [256, 256],
        activation: str = 'relu',
        shared_layers: int = 1
    ):
        super().__init__()

        self.shared_layers = shared_layers

        # Shared feature extraction
        shared = []
        input_dim = obs_dim
        for i in range(shared_layers):
            shared.append(nn.Linear(input_dim, hidden_dims[i]))
            if activation == 'relu':
                shared.append(nn.ReLU())
            elif activation == 'tanh':
                shared.append(nn.Tanh())
            input_dim = hidden_dims[i]

        self.shared = nn.Sequential(*shared) if shared else nn.Identity()

        # Actor head
        actor_layers = []
        for i in range(shared_layers, len(hidden_dims)):
            actor_layers.append(nn.Linear(input_dim, hidden_dims[i]))
            if activation == 'relu':
                actor_layers.append(nn.ReLU())
            input_dim = hidden_dims[i]

        self.actor_mlp = nn.Sequential(*actor_layers) if actor_layers else nn.Identity()
        self.mean_head = nn.Linear(hidden_dims[-1], action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        # Critic head
        critic_layers = []
        input_dim = hidden_dims[shared_layers - 1] if shared_layers > 0 else obs_dim
        for i in range(shared_layers, len(hidden_dims)):
            critic_layers.append(nn.Linear(input_dim, hidden_dims[i]))
            if activation == 'relu':
                critic_layers.append(nn.ReLU())
            input_dim = hidden_dims[i]

        self.critic_mlp = nn.Sequential(*critic_layers) if critic_layers else nn.Identity()
        self.value_head = nn.Linear(hidden_dims[-1], 1)

        # Initialize
        self.apply(lambda m: init_weights(m, gain=np.sqrt(2)))
        init_weights(self.mean_head, gain=0.01)
        init_weights(self.value_head, gain=1.0)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning mean, log_std, and value."""
        shared_features = self.shared(obs)

        # Actor
        actor_features = self.actor_mlp(shared_features)
        mean = self.mean_head(actor_features)
        log_std = self.log_std.expand_as(mean)

        # Critic
        critic_features = self.critic_mlp(shared_features)
        value = self.value_head(critic_features)

        return mean, log_std, value

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get action, log_prob, entropy, and value."""
        mean, log_std, value = self.forward(obs)
        std = log_std.exp()
        dist = Normal(mean, std)

        if action is None:
            if deterministic:
                action = mean
            else:
                action = dist.rsample()

        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)

        return torch.tanh(action), log_prob, entropy, value


class GRUActorCritic(nn.Module):
    """
    GRU-based Actor-Critic for temporal modeling.

    Maintains hidden state across time steps for sequence modeling.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        gru_layers: int = 1
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.gru_layers = gru_layers

        # Input projection
        self.input_proj = nn.Linear(obs_dim, hidden_dim)

        # GRU layer
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=gru_layers,
            batch_first=True
        )

        # Actor head
        self.actor_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        # Critic head
        self.critic_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        # Initialize
        self.apply(lambda m: init_weights(m, gain=np.sqrt(2)))

    def forward(
        self,
        obs: torch.Tensor,
        hidden: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with hidden state.

        Args:
            obs: Observation tensor [batch, seq_len, obs_dim] or [batch, obs_dim]
            hidden: Hidden state [gru_layers, batch, hidden_dim]

        Returns:
            mean, log_std, value, new_hidden
        """
        # Handle 2D input (add sequence dimension)
        if obs.dim() == 2:
            obs = obs.unsqueeze(1)

        batch_size = obs.size(0)

        # Initialize hidden state if not provided
        if hidden is None:
            hidden = torch.zeros(
                self.gru_layers, batch_size, self.hidden_dim,
                device=obs.device
            )

        # Input projection
        x = F.relu(self.input_proj(obs))

        # GRU forward
        gru_out, new_hidden = self.gru(x, hidden)

        # Use last output for action/value
        features = gru_out[:, -1, :]

        # Actor
        mean = self.actor_mlp(features)
        log_std = self.log_std.expand_as(mean)

        # Critic
        value = self.critic_mlp(features)

        return mean, log_std, value, new_hidden

    def get_initial_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Get initial hidden state."""
        return torch.zeros(self.gru_layers, batch_size, self.hidden_dim, device=device)


class LSTMActorCritic(nn.Module):
    """
    LSTM-based Actor-Critic for temporal modeling.

    Maintains hidden and cell states for long-term dependencies.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        lstm_layers: int = 1
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.lstm_layers = lstm_layers

        # Input projection
        self.input_proj = nn.Linear(obs_dim, hidden_dim)

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True
        )

        # Actor head
        self.actor_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        # Critic head
        self.critic_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        # Initialize
        self.apply(lambda m: init_weights(m, gain=np.sqrt(2)))

    def forward(
        self,
        obs: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass with hidden state.

        Args:
            obs: Observation tensor
            hidden: Tuple of (h, c) hidden and cell states

        Returns:
            mean, log_std, value, new_hidden
        """
        if obs.dim() == 2:
            obs = obs.unsqueeze(1)

        batch_size = obs.size(0)

        # Initialize hidden state if not provided
        if hidden is None:
            h = torch.zeros(self.lstm_layers, batch_size, self.hidden_dim, device=obs.device)
            c = torch.zeros(self.lstm_layers, batch_size, self.hidden_dim, device=obs.device)
            hidden = (h, c)

        # Input projection
        x = F.relu(self.input_proj(obs))

        # LSTM forward
        lstm_out, new_hidden = self.lstm(x, hidden)

        # Use last output
        features = lstm_out[:, -1, :]

        # Actor
        mean = self.actor_mlp(features)
        log_std = self.log_std.expand_as(mean)

        # Critic
        value = self.critic_mlp(features)

        return mean, log_std, value, new_hidden

    def get_initial_hidden(
        self,
        batch_size: int,
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get initial hidden and cell states."""
        h = torch.zeros(self.lstm_layers, batch_size, self.hidden_dim, device=device)
        c = torch.zeros(self.lstm_layers, batch_size, self.hidden_dim, device=device)
        return (h, c)
