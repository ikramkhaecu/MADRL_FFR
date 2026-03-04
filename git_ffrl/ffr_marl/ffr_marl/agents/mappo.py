"""
Multi-Agent Proximal Policy Optimization (MAPPO).

Implements MAPPO with:
- Centralized training, decentralized execution (CTDE)
- Shared critic with global state
- Individual actors per agent
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
from typing import Dict, List, Optional, Tuple

from ffr_marl.agents.base_agent import BaseAgent, RolloutBuffer
from ffr_marl.models.networks import ActorNetwork, CriticNetwork, GRUActorCritic, LSTMActorCritic


class MAPPO(BaseAgent):
    """
    Multi-Agent PPO with centralized critic.

    Each agent has its own actor network, but shares a centralized
    critic that takes the global state as input.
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

        # Network architecture
        hidden_dims = self.config.get('hidden_dims', [256, 256])
        self.use_rnn = self.config.get('use_rnn', False)
        self.rnn_type = self.config.get('rnn_type', 'gru')

        # Create actor networks (one per agent or shared)
        self.share_actor = self.config.get('share_actor', True)

        if self.share_actor:
            if self.use_rnn:
                if self.rnn_type == 'gru':
                    self.actor = GRUActorCritic(obs_dim, action_dim, hidden_dims[0]).to(self.device)
                else:
                    self.actor = LSTMActorCritic(obs_dim, action_dim, hidden_dims[0]).to(self.device)
            else:
                self.actor = ActorNetwork(obs_dim, action_dim, hidden_dims).to(self.device)
            self.actors = {aid: self.actor for aid in agent_ids}
        else:
            self.actors = {}
            for aid in agent_ids:
                if self.use_rnn:
                    if self.rnn_type == 'gru':
                        self.actors[aid] = GRUActorCritic(obs_dim, action_dim, hidden_dims[0]).to(self.device)
                    else:
                        self.actors[aid] = LSTMActorCritic(obs_dim, action_dim, hidden_dims[0]).to(self.device)
                else:
                    self.actors[aid] = ActorNetwork(obs_dim, action_dim, hidden_dims).to(self.device)

        # Centralized critic (takes global state)
        global_obs_dim = obs_dim * n_agents
        self.critic = CriticNetwork(
            global_obs_dim,
            hidden_dims,
            centralized=True,
            n_agents=n_agents
        ).to(self.device)

        # Optimizers
        actor_params = []
        for actor in set(self.actors.values()):
            actor_params.extend(actor.parameters())

        self.actor_optimizer = optim.Adam(actor_params, lr=self.lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=self.lr)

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
        """Select actions for all agents."""
        actions = {}
        log_probs = {}
        values = {}

        # Get global state for critic
        global_state = np.concatenate([observations[aid] for aid in self.agent_ids])
        global_state_tensor = torch.FloatTensor(global_state).unsqueeze(0).to(self.device)

        # Get value from centralized critic
        with torch.no_grad():
            value = self.critic(global_state_tensor).item()

        for aid in self.agent_ids:
            obs = torch.FloatTensor(observations[aid]).unsqueeze(0).to(self.device)
            actor = self.actors[aid]

            with torch.no_grad():
                if self.use_rnn:
                    mean, log_std, _, self.hidden_states[aid] = actor(obs, self.hidden_states[aid])
                else:
                    mean, log_std = actor(obs)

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
            values[aid] = value  # Shared value from centralized critic

        return actions, log_probs, values

    def update(self) -> Dict[str, float]:
        """Update policy using PPO objective."""
        # Compute returns and advantages
        last_values = {}
        global_state = np.concatenate([
            self.buffer.observations[-1, i] for i in range(self.n_agents)
        ])
        global_state_tensor = torch.FloatTensor(global_state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            last_value = self.critic(global_state_tensor).item()

        for aid in self.agent_ids:
            last_values[aid] = last_value

        self.buffer.compute_returns_and_advantages(last_values, self.agent_ids)

        # Training metrics
        total_actor_loss = 0
        total_critic_loss = 0
        total_entropy = 0
        n_updates = 0

        # PPO update epochs
        for epoch in range(self.n_epochs):
            for batch in self.buffer.get_batches(self.batch_size):
                actor_loss, entropy = self._update_actor(batch)
                critic_loss = self._update_critic(batch)

                total_actor_loss += actor_loss
                total_critic_loss += critic_loss
                total_entropy += entropy
                n_updates += 1

        self.training_step += 1
        self.buffer.reset()

        # Reset hidden states
        if self.use_rnn:
            self.hidden_states = {aid: None for aid in self.agent_ids}

        return {
            'actor_loss': total_actor_loss / n_updates,
            'critic_loss': total_critic_loss / n_updates,
            'entropy': total_entropy / n_updates,
            'training_step': self.training_step
        }

    def _update_actor(self, batch: Dict[str, torch.Tensor]) -> Tuple[float, float]:
        """Update actor networks using clipped PPO objective."""
        observations = batch['observations']  # [batch, n_agents, obs_dim]
        actions = batch['actions']  # [batch, n_agents, action_dim]
        old_log_probs = batch['log_probs']  # [batch, n_agents]
        advantages = batch['advantages']  # [batch, n_agents]

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_loss = 0
        total_entropy = 0

        for i, aid in enumerate(self.agent_ids):
            obs = observations[:, i, :]
            act = actions[:, i, :]
            old_lp = old_log_probs[:, i]
            adv = advantages[:, i]

            actor = self.actors[aid]

            if self.use_rnn:
                mean, log_std, _, _ = actor(obs)
            else:
                mean, log_std = actor(obs)

            std = log_std.exp()
            dist = Normal(mean, std)

            # Compute new log probs
            log_prob = dist.log_prob(act).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1).mean()

            # PPO clipped objective
            ratio = torch.exp(log_prob - old_lp)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * adv
            actor_loss = -torch.min(surr1, surr2).mean()

            # Entropy bonus
            actor_loss = actor_loss - self.entropy_coef * entropy

            total_loss += actor_loss.item()
            total_entropy += entropy.item()

        # Backprop (for shared actor, this updates once)
        self.actor_optimizer.zero_grad()

        # Recompute loss for backprop
        combined_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        for i, aid in enumerate(self.agent_ids):
            obs = observations[:, i, :]
            act = actions[:, i, :]
            old_lp = old_log_probs[:, i]
            adv = advantages[:, i]

            actor = self.actors[aid]

            if self.use_rnn:
                mean, log_std, _, _ = actor(obs)
            else:
                mean, log_std = actor(obs)

            std = log_std.exp()
            dist = Normal(mean, std)
            log_prob = dist.log_prob(act).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1).mean()

            ratio = torch.exp(log_prob - old_lp)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * adv
            actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy

            combined_loss = combined_loss + actor_loss

        combined_loss.backward()
        nn.utils.clip_grad_norm_(self.actor_optimizer.param_groups[0]['params'], self.max_grad_norm)
        self.actor_optimizer.step()

        return total_loss / self.n_agents, total_entropy / self.n_agents

    def _update_critic(self, batch: Dict[str, torch.Tensor]) -> float:
        """Update centralized critic."""
        global_states = batch['global_states']
        returns = batch['returns']

        # Use mean return across agents for centralized critic
        returns_mean = returns.mean(dim=1, keepdim=True)

        values = self.critic(global_states)
        critic_loss = nn.MSELoss()(values, returns_mean)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optimizer.step()

        return critic_loss.item()

    def get_state_dict(self) -> Dict:
        """Get model state dictionary."""
        state_dict = {
            'critic': self.critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
        }

        if self.share_actor:
            state_dict['actor'] = self.actor.state_dict()
        else:
            for aid, actor in self.actors.items():
                state_dict[f'actor_{aid}'] = actor.state_dict()

        return state_dict

    def set_state_dict(self, state_dict: Dict):
        """Set model state dictionary."""
        self.critic.load_state_dict(state_dict['critic'])
        self.actor_optimizer.load_state_dict(state_dict['actor_optimizer'])
        self.critic_optimizer.load_state_dict(state_dict['critic_optimizer'])

        if self.share_actor:
            self.actor.load_state_dict(state_dict['actor'])
        else:
            for aid in self.agent_ids:
                self.actors[aid].load_state_dict(state_dict[f'actor_{aid}'])
