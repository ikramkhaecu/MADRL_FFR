"""
Independent Proximal Policy Optimization (IPPO).

Each agent learns independently with its own actor and critic,
treating other agents as part of the environment.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
from typing import Dict, List, Optional, Tuple

from ffr_marl.agents.base_agent import BaseAgent, RolloutBuffer
from ffr_marl.models.networks import ActorCriticNetwork, GRUActorCritic, LSTMActorCritic


class IPPO(BaseAgent):
    """
    Independent PPO - each agent learns independently.

    No parameter sharing or centralized components.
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
        self.use_rnn = self.config.get('use_rnn', False)
        self.rnn_type = self.config.get('rnn_type', 'gru')

        # Create independent actor-critic networks
        self.networks = {}
        self.optimizers = {}

        for aid in agent_ids:
            if self.use_rnn:
                if self.rnn_type == 'gru':
                    network = GRUActorCritic(obs_dim, action_dim, hidden_dims[0]).to(self.device)
                else:
                    network = LSTMActorCritic(obs_dim, action_dim, hidden_dims[0]).to(self.device)
            else:
                network = ActorCriticNetwork(obs_dim, action_dim, hidden_dims).to(self.device)

            self.networks[aid] = network
            self.optimizers[aid] = optim.Adam(network.parameters(), lr=self.lr)

        # Rollout buffer
        self.buffer = RolloutBuffer(
            self.buffer_size,
            obs_dim,
            action_dim,
            n_agents,
            self.gamma,
            self.gae_lambda,
            self.device
        )

        # RNN hidden states
        self.hidden_states = {aid: None for aid in agent_ids}

    def select_action(
        self,
        observations: Dict[str, np.ndarray],
        deterministic: bool = False
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, float]]:
        """Select actions independently for each agent."""
        actions = {}
        log_probs = {}
        values = {}

        for aid in self.agent_ids:
            obs = torch.FloatTensor(observations[aid]).unsqueeze(0).to(self.device)
            network = self.networks[aid]

            with torch.no_grad():
                if self.use_rnn:
                    mean, log_std, value, self.hidden_states[aid] = network(obs, self.hidden_states[aid])
                else:
                    mean, log_std, value = network(obs)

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
            values[aid] = value.item()

        return actions, log_probs, values

    def update(self) -> Dict[str, float]:
        """Update each agent's policy independently."""
        # Compute returns and advantages
        last_values = {}
        for i, aid in enumerate(self.agent_ids):
            obs = torch.FloatTensor(self.buffer.observations[-1, i]).unsqueeze(0).to(self.device)
            network = self.networks[aid]

            with torch.no_grad():
                if self.use_rnn:
                    _, _, value, _ = network(obs, self.hidden_states[aid])
                else:
                    _, _, value = network(obs)
                last_values[aid] = value.item()

        self.buffer.compute_returns_and_advantages(last_values, self.agent_ids)

        # Training metrics
        metrics = {
            'actor_loss': 0,
            'critic_loss': 0,
            'entropy': 0,
        }
        n_updates = 0

        # Update each agent
        for epoch in range(self.n_epochs):
            for batch in self.buffer.get_batches(self.batch_size):
                for i, aid in enumerate(self.agent_ids):
                    obs = batch['observations'][:, i, :]
                    act = batch['actions'][:, i, :]
                    old_log_prob = batch['log_probs'][:, i]
                    advantage = batch['advantages'][:, i]
                    returns = batch['returns'][:, i]

                    # Normalize advantages
                    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

                    network = self.networks[aid]
                    optimizer = self.optimizers[aid]

                    if self.use_rnn:
                        mean, log_std, value, _ = network(obs)
                    else:
                        mean, log_std, value = network(obs)

                    std = log_std.exp()
                    dist = Normal(mean, std)

                    log_prob = dist.log_prob(act).sum(dim=-1)
                    entropy = dist.entropy().sum(dim=-1).mean()

                    # PPO clipped objective
                    ratio = torch.exp(log_prob - old_log_prob)
                    surr1 = ratio * advantage
                    surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantage
                    actor_loss = -torch.min(surr1, surr2).mean()

                    # Value loss
                    value_loss = nn.MSELoss()(value.squeeze(), returns)

                    # Combined loss
                    loss = actor_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(network.parameters(), self.max_grad_norm)
                    optimizer.step()

                    metrics['actor_loss'] += actor_loss.item()
                    metrics['critic_loss'] += value_loss.item()
                    metrics['entropy'] += entropy.item()
                    n_updates += 1

        self.training_step += 1
        self.buffer.reset()

        # Reset hidden states
        if self.use_rnn:
            self.hidden_states = {aid: None for aid in self.agent_ids}

        return {
            'actor_loss': metrics['actor_loss'] / n_updates,
            'critic_loss': metrics['critic_loss'] / n_updates,
            'entropy': metrics['entropy'] / n_updates,
            'training_step': self.training_step
        }

    def get_state_dict(self) -> Dict:
        """Get model state dictionary."""
        state_dict = {}
        for aid in self.agent_ids:
            state_dict[f'network_{aid}'] = self.networks[aid].state_dict()
            state_dict[f'optimizer_{aid}'] = self.optimizers[aid].state_dict()
        return state_dict

    def set_state_dict(self, state_dict: Dict):
        """Set model state dictionary."""
        for aid in self.agent_ids:
            self.networks[aid].load_state_dict(state_dict[f'network_{aid}'])
            self.optimizers[aid].load_state_dict(state_dict[f'optimizer_{aid}'])
