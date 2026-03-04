"""
Multi-Agent Advantage Actor-Critic (MAA2C).

Implements A2C with centralized critic and decentralized actors.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
from typing import Dict, List, Optional, Tuple

from ffr_marl.agents.base_agent import BaseAgent, RolloutBuffer
from ffr_marl.models.networks import ActorNetwork, CriticNetwork


class MAA2C(BaseAgent):
    """
    Multi-Agent A2C with centralized critic.

    Uses advantage function without PPO clipping.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        n_agents: int,
        agent_ids: List[str],
        config: Optional[Dict] = None,
        device: Optional[torch.device] = None
    ):
        super().__init__(obs_dim, action_dim, n_agents, agent_ids, config, device)

        hidden_dims = self.config.get('hidden_dims', [256, 256])

        # Shared actor
        self.actor = ActorNetwork(obs_dim, action_dim, hidden_dims).to(self.device)

        # Centralized critic
        global_obs_dim = obs_dim * n_agents
        self.critic = CriticNetwork(global_obs_dim, hidden_dims).to(self.device)

        # Single optimizer for both
        self.optimizer = optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=self.lr
        )

        # Rollout buffer (smaller for A2C - uses single trajectory)
        self.buffer_size = self.config.get('buffer_size', 128)
        self.buffer = RolloutBuffer(
            self.buffer_size,
            obs_dim,
            action_dim,
            n_agents,
            self.gamma,
            self.gae_lambda,
            self.device
        )

    def select_action(
        self,
        observations: Dict[str, np.ndarray],
        deterministic: bool = False
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, float]]:
        """Select actions for all agents."""
        actions = {}
        log_probs = {}
        values = {}

        # Global state for critic
        global_state = np.concatenate([observations[aid] for aid in self.agent_ids])
        global_state_tensor = torch.FloatTensor(global_state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            value = self.critic(global_state_tensor).item()

        for aid in self.agent_ids:
            obs = torch.FloatTensor(observations[aid]).unsqueeze(0).to(self.device)

            with torch.no_grad():
                mean, log_std = self.actor(obs)
                std = log_std.exp()
                dist = Normal(mean, std)

                if deterministic:
                    action = mean
                else:
                    action = dist.sample()

                log_prob = dist.log_prob(action).sum(dim=-1)
                action = torch.tanh(action)

            actions[aid] = action.cpu().numpy().flatten()
            log_probs[aid] = log_prob.item()
            values[aid] = value

        return actions, log_probs, values

    def update(self) -> Dict[str, float]:
        """Update using A2C objective (no clipping)."""
        # Compute returns and advantages
        global_state = np.concatenate([
            self.buffer.observations[-1, i] for i in range(self.n_agents)
        ])
        global_state_tensor = torch.FloatTensor(global_state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            last_value = self.critic(global_state_tensor).item()

        last_values = {aid: last_value for aid in self.agent_ids}
        self.buffer.compute_returns_and_advantages(last_values, self.agent_ids)

        # Get all data
        observations = torch.FloatTensor(self.buffer.observations).to(self.device)
        actions = torch.FloatTensor(self.buffer.actions).to(self.device)
        advantages = torch.FloatTensor(self.buffer.advantages).to(self.device)
        returns = torch.FloatTensor(self.buffer.returns).to(self.device)
        global_states = torch.FloatTensor(self.buffer.global_states).to(self.device)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Compute actor loss
        total_actor_loss = 0
        total_entropy = 0

        for i, aid in enumerate(self.agent_ids):
            obs = observations[:, i, :]
            act = actions[:, i, :]
            adv = advantages[:, i]

            mean, log_std = self.actor(obs)
            std = log_std.exp()
            dist = Normal(mean, std)

            log_prob = dist.log_prob(act).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1).mean()

            # A2C objective: -log_prob * advantage
            actor_loss = -(log_prob * adv).mean()

            total_actor_loss += actor_loss
            total_entropy += entropy

        # Critic loss
        values = self.critic(global_states)
        returns_mean = returns.mean(dim=1, keepdim=True)
        critic_loss = nn.MSELoss()(values, returns_mean)

        # Combined loss
        loss = total_actor_loss / self.n_agents + self.value_coef * critic_loss - self.entropy_coef * total_entropy / self.n_agents

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            self.max_grad_norm
        )
        self.optimizer.step()

        self.training_step += 1
        self.buffer.reset()

        return {
            'actor_loss': (total_actor_loss / self.n_agents).item(),
            'critic_loss': critic_loss.item(),
            'entropy': (total_entropy / self.n_agents).item(),
            'training_step': self.training_step
        }

    def get_state_dict(self) -> Dict:
        return {
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'optimizer': self.optimizer.state_dict()
        }

    def set_state_dict(self, state_dict: Dict):
        self.actor.load_state_dict(state_dict['actor'])
        self.critic.load_state_dict(state_dict['critic'])
        self.optimizer.load_state_dict(state_dict['optimizer'])
