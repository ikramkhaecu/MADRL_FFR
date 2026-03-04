"""
Frequency-Aware Multi-Agent PPO (FreqMAPPO).

Novel algorithm that weights advantages based on frequency deviation
severity, emphasizing learning during disturbance events.

Key Innovation: Frequency-weighted advantage estimation
- Higher learning signal during frequency disturbances
- Temporal weighting based on disturbance trajectory
- Adaptive importance sampling for FFR-critical states
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import deque

from ffr_marl.agents.mappo import MAPPO
from ffr_marl.agents.base_agent import RolloutBuffer


class FrequencyWeightedBuffer(RolloutBuffer):
    """
    Extended buffer that tracks frequency data for weighted advantages.
    """

    def __init__(
        self,
        buffer_size: int,
        obs_dim: int,
        action_dim: int,
        n_agents: int,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        device: torch.device = torch.device('cpu'),
        freq_weight_eta: float = 2.0,
        f_nom: float = 50.0,
        f_max_dev: float = 0.5
    ):
        super().__init__(buffer_size, obs_dim, action_dim, n_agents, gamma, gae_lambda, device)

        self.freq_weight_eta = freq_weight_eta
        self.f_nom = f_nom
        self.f_max_dev = f_max_dev

        # Frequency tracking
        self.frequencies = np.zeros(buffer_size, dtype=np.float32)
        self.rocofs = np.zeros(buffer_size, dtype=np.float32)
        self.freq_weights = np.zeros(buffer_size, dtype=np.float32)

    def reset(self):
        super().reset()
        self.frequencies = np.zeros(self.buffer_size, dtype=np.float32)
        self.rocofs = np.zeros(self.buffer_size, dtype=np.float32)
        self.freq_weights = np.zeros(self.buffer_size, dtype=np.float32)

    def add_with_frequency(
        self,
        obs: Dict[str, np.ndarray],
        actions: Dict[str, np.ndarray],
        rewards: Dict[str, float],
        values: Dict[str, float],
        log_probs: Dict[str, float],
        dones: Dict[str, bool],
        agent_ids: List[str],
        frequency: float,
        rocof: float
    ):
        """Add experience with frequency data."""
        # Store frequency info
        self.frequencies[self.ptr] = frequency
        self.rocofs[self.ptr] = rocof

        # Standard add
        self.add(obs, actions, rewards, values, log_probs, dones, agent_ids)

    def compute_frequency_weights(self):
        """
        Compute frequency-based weights for advantages.

        Weight formula: w_t = 1 + eta * (|delta_f| / f_max_dev)

        This amplifies learning signal during disturbances.
        """
        for t in range(self.buffer_size):
            delta_f = abs(self.frequencies[t] - self.f_nom)

            # Base weight
            base_weight = 1.0 + self.freq_weight_eta * (delta_f / self.f_max_dev)

            # RoCoF bonus: additional weight for high RoCoF
            rocof_weight = 1.0 + 0.5 * abs(self.rocofs[t])

            # Combined weight
            self.freq_weights[t] = base_weight * rocof_weight

        # Normalize weights to prevent exploding gradients
        self.freq_weights = self.freq_weights / (self.freq_weights.mean() + 1e-8)

    def compute_returns_and_advantages(self, last_values: Dict[str, float], agent_ids: List[str]):
        """Compute frequency-weighted returns and advantages."""
        # First compute standard GAE advantages
        super().compute_returns_and_advantages(last_values, agent_ids)

        # Compute frequency weights
        self.compute_frequency_weights()

        # Apply frequency weights to advantages
        for i in range(self.n_agents):
            self.advantages[:, i] = self.advantages[:, i] * self.freq_weights


class FreqMAPPO(MAPPO):
    """
    Frequency-Aware Multi-Agent PPO.

    Extends MAPPO with:
    1. Frequency-weighted advantage estimation
    2. Adaptive learning rate based on disturbance severity
    3. Priority experience replay for disturbance events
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
        # Add frequency-specific config
        config = config or {}
        config.setdefault('freq_weight_eta', 2.0)
        config.setdefault('f_nom', 50.0)
        config.setdefault('f_max_dev', 0.5)
        config.setdefault('adaptive_lr', True)
        config.setdefault('priority_replay', True)

        super().__init__(obs_dim, action_dim, n_agents, agent_ids, config, device)

        # Replace buffer with frequency-weighted version
        self.buffer = FrequencyWeightedBuffer(
            self.buffer_size,
            obs_dim,
            action_dim,
            n_agents,
            self.gamma,
            self.gae_lambda,
            self.device,
            freq_weight_eta=config['freq_weight_eta'],
            f_nom=config['f_nom'],
            f_max_dev=config['f_max_dev']
        )

        # Frequency tracking for adaptive learning
        self.freq_history = deque(maxlen=1000)
        self.rocof_history = deque(maxlen=1000)

        # Adaptive learning rate parameters
        self.base_lr = self.lr
        self.lr_scale_min = 0.5
        self.lr_scale_max = 2.0

        # Priority replay parameters
        self.disturbance_threshold = 0.1  # Hz deviation to flag as disturbance
        self.priority_ratio = 0.7  # Fraction of batch from disturbance events

    def store_transition_with_frequency(
        self,
        obs: Dict[str, np.ndarray],
        actions: Dict[str, np.ndarray],
        rewards: Dict[str, float],
        values: Dict[str, float],
        log_probs: Dict[str, float],
        dones: Dict[str, bool],
        frequency: float,
        rocof: float
    ):
        """Store transition with frequency information."""
        self.buffer.add_with_frequency(
            obs, actions, rewards, values, log_probs, dones,
            self.agent_ids, frequency, rocof
        )

        # Track frequency history
        self.freq_history.append(frequency)
        self.rocof_history.append(rocof)

    def update(self) -> Dict[str, float]:
        """Update with frequency-aware modifications."""
        # Adaptive learning rate based on recent frequency conditions
        if self.config.get('adaptive_lr', True):
            self._adjust_learning_rate()

        # Compute frequency-weighted advantages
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

        # PPO update epochs with priority sampling
        for epoch in range(self.n_epochs):
            batches = self._get_priority_batches() if self.config.get('priority_replay', True) else self.buffer.get_batches(self.batch_size)

            for batch in batches:
                actor_loss, entropy = self._update_actor(batch)
                critic_loss = self._update_critic(batch)

                total_actor_loss += actor_loss
                total_critic_loss += critic_loss
                total_entropy += entropy
                n_updates += 1

        self.training_step += 1
        self.buffer.reset()

        if self.use_rnn:
            self.hidden_states = {aid: None for aid in self.agent_ids}

        return {
            'actor_loss': total_actor_loss / n_updates,
            'critic_loss': total_critic_loss / n_updates,
            'entropy': total_entropy / n_updates,
            'training_step': self.training_step,
            'lr': self.lr,
            'avg_freq_weight': float(self.buffer.freq_weights.mean()) if hasattr(self.buffer, 'freq_weights') else 1.0
        }

    def _adjust_learning_rate(self):
        """Adjust learning rate based on frequency conditions."""
        if len(self.freq_history) < 100:
            return

        # Calculate recent frequency deviation
        recent_freqs = list(self.freq_history)[-100:]
        avg_deviation = np.mean([abs(f - self.config['f_nom']) for f in recent_freqs])

        # Scale learning rate: higher deviation -> higher learning rate
        lr_scale = 1.0 + (avg_deviation / self.config['f_max_dev'])
        lr_scale = np.clip(lr_scale, self.lr_scale_min, self.lr_scale_max)

        self.lr = self.base_lr * lr_scale

        # Update optimizer learning rate
        for param_group in self.actor_optimizer.param_groups:
            param_group['lr'] = self.lr
        for param_group in self.critic_optimizer.param_groups:
            param_group['lr'] = self.lr

    def _get_priority_batches(self):
        """Generate batches with priority sampling for disturbance events."""
        # Identify disturbance indices
        deviations = np.abs(self.buffer.frequencies - self.config['f_nom'])
        disturbance_mask = deviations > self.disturbance_threshold

        disturbance_indices = np.where(disturbance_mask)[0]
        normal_indices = np.where(~disturbance_mask)[0]

        # Calculate samples from each category
        n_disturbance = int(self.batch_size * self.priority_ratio)
        n_normal = self.batch_size - n_disturbance

        # Handle edge cases
        if len(disturbance_indices) < n_disturbance:
            n_disturbance = len(disturbance_indices)
            n_normal = self.batch_size - n_disturbance

        if len(normal_indices) < n_normal:
            n_normal = len(normal_indices)
            n_disturbance = min(len(disturbance_indices), self.batch_size - n_normal)

        # Generate batches
        for _ in range(self.buffer_size // self.batch_size):
            if n_disturbance > 0 and len(disturbance_indices) > 0:
                dist_samples = np.random.choice(disturbance_indices, size=n_disturbance, replace=True)
            else:
                dist_samples = np.array([], dtype=int)

            if n_normal > 0 and len(normal_indices) > 0:
                norm_samples = np.random.choice(normal_indices, size=n_normal, replace=True)
            else:
                norm_samples = np.array([], dtype=int)

            batch_indices = np.concatenate([dist_samples, norm_samples]).astype(int)
            np.random.shuffle(batch_indices)

            yield {
                'observations': torch.FloatTensor(self.buffer.observations[batch_indices]).to(self.device),
                'actions': torch.FloatTensor(self.buffer.actions[batch_indices]).to(self.device),
                'log_probs': torch.FloatTensor(self.buffer.log_probs[batch_indices]).to(self.device),
                'advantages': torch.FloatTensor(self.buffer.advantages[batch_indices]).to(self.device),
                'returns': torch.FloatTensor(self.buffer.returns[batch_indices]).to(self.device),
                'global_states': torch.FloatTensor(self.buffer.global_states[batch_indices]).to(self.device),
                'freq_weights': torch.FloatTensor(self.buffer.freq_weights[batch_indices]).to(self.device),
            }

    def _update_actor(self, batch: Dict[str, torch.Tensor]) -> Tuple[float, float]:
        """Update actor with frequency-weighted advantages."""
        observations = batch['observations']
        actions = batch['actions']
        old_log_probs = batch['log_probs']
        advantages = batch['advantages']  # Already frequency-weighted

        # Additional frequency weighting if available
        if 'freq_weights' in batch:
            freq_weights = batch['freq_weights'].unsqueeze(-1)
        else:
            freq_weights = torch.ones_like(advantages.unsqueeze(-1))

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

            log_prob = dist.log_prob(act).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1).mean()

            # PPO clipped objective with frequency weighting
            ratio = torch.exp(log_prob - old_lp)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * adv
            actor_loss = -torch.min(surr1, surr2).mean()

            actor_loss = actor_loss - self.entropy_coef * entropy

            total_loss += actor_loss.item()
            total_entropy += entropy.item()

        # Backprop
        self.actor_optimizer.zero_grad()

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

    def get_state_dict(self) -> Dict:
        """Get state dict including FreqMAPPO specific parameters."""
        state_dict = super().get_state_dict()
        state_dict['freq_weight_eta'] = self.config['freq_weight_eta']
        state_dict['base_lr'] = self.base_lr
        return state_dict

    def set_state_dict(self, state_dict: Dict):
        """Set state dict."""
        super().set_state_dict(state_dict)
        if 'freq_weight_eta' in state_dict:
            self.config['freq_weight_eta'] = state_dict['freq_weight_eta']
        if 'base_lr' in state_dict:
            self.base_lr = state_dict['base_lr']
