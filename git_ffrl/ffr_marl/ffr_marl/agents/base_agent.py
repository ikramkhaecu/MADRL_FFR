"""
Base Agent Class for MARL Algorithms.

Provides common functionality for all multi-agent RL algorithms.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from collections import deque
from abc import ABC, abstractmethod
import os


class RolloutBuffer:
    """
    Buffer for storing rollout experiences.

    Stores observations, actions, rewards, values, and log_probs
    for computing policy gradients.
    """

    def __init__(
        self,
        buffer_size: int,
        obs_dim: int,
        action_dim: int,
        n_agents: int,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        device: torch.device = torch.device('cpu')
    ):
        self.buffer_size = buffer_size
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_agents = n_agents
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = device

        self.reset()

    def reset(self):
        """Reset all buffers."""
        self.observations = np.zeros((self.buffer_size, self.n_agents, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.buffer_size, self.n_agents, self.action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.buffer_size, self.n_agents), dtype=np.float32)
        self.values = np.zeros((self.buffer_size, self.n_agents), dtype=np.float32)
        self.log_probs = np.zeros((self.buffer_size, self.n_agents), dtype=np.float32)
        self.dones = np.zeros((self.buffer_size, self.n_agents), dtype=np.float32)

        # For centralized critic
        self.global_states = np.zeros((self.buffer_size, self.n_agents * self.obs_dim), dtype=np.float32)

        # Computed after rollout
        self.advantages = np.zeros((self.buffer_size, self.n_agents), dtype=np.float32)
        self.returns = np.zeros((self.buffer_size, self.n_agents), dtype=np.float32)

        self.ptr = 0
        self.full = False

    def add(
        self,
        obs: Dict[str, np.ndarray],
        actions: Dict[str, np.ndarray],
        rewards: Dict[str, float],
        values: Dict[str, float],
        log_probs: Dict[str, float],
        dones: Dict[str, bool],
        agent_ids: List[str]
    ):
        """Add experience to buffer."""
        for i, agent_id in enumerate(agent_ids):
            self.observations[self.ptr, i] = obs[agent_id]
            self.actions[self.ptr, i] = actions[agent_id]
            self.rewards[self.ptr, i] = rewards[agent_id]
            self.values[self.ptr, i] = values[agent_id]
            self.log_probs[self.ptr, i] = log_probs[agent_id]
            self.dones[self.ptr, i] = float(dones[agent_id])

        # Global state (concatenation of all agent observations)
        self.global_states[self.ptr] = np.concatenate([obs[aid] for aid in agent_ids])

        self.ptr += 1
        if self.ptr >= self.buffer_size:
            self.full = True
            self.ptr = 0

    def compute_returns_and_advantages(self, last_values: Dict[str, float], agent_ids: List[str]):
        """
        Compute returns and advantages using GAE.

        Args:
            last_values: Value estimates for the last state
            agent_ids: List of agent identifiers
        """
        for i, agent_id in enumerate(agent_ids):
            last_value = last_values[agent_id]
            last_gae_lam = 0

            for t in reversed(range(self.buffer_size)):
                if t == self.buffer_size - 1:
                    next_value = last_value
                    next_non_terminal = 1.0 - self.dones[t, i]
                else:
                    next_value = self.values[t + 1, i]
                    next_non_terminal = 1.0 - self.dones[t, i]

                delta = self.rewards[t, i] + self.gamma * next_value * next_non_terminal - self.values[t, i]
                last_gae_lam = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam
                self.advantages[t, i] = last_gae_lam

            self.returns[:, i] = self.advantages[:, i] + self.values[:, i]

    def get_batches(self, batch_size: int, shuffle: bool = True):
        """
        Generate batches for training.

        Yields:
            Dictionary containing batch data
        """
        indices = np.arange(self.buffer_size)
        if shuffle:
            np.random.shuffle(indices)

        for start in range(0, self.buffer_size, batch_size):
            end = start + batch_size
            batch_indices = indices[start:end]

            yield {
                'observations': torch.FloatTensor(self.observations[batch_indices]).to(self.device),
                'actions': torch.FloatTensor(self.actions[batch_indices]).to(self.device),
                'log_probs': torch.FloatTensor(self.log_probs[batch_indices]).to(self.device),
                'advantages': torch.FloatTensor(self.advantages[batch_indices]).to(self.device),
                'returns': torch.FloatTensor(self.returns[batch_indices]).to(self.device),
                'global_states': torch.FloatTensor(self.global_states[batch_indices]).to(self.device),
            }


class BaseAgent(ABC):
    """
    Abstract base class for MARL agents.

    Subclasses must implement:
    - select_action: Choose action given observation
    - update: Update policy from experience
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
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_agents = n_agents
        self.agent_ids = agent_ids
        self.config = config or {}

        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Training parameters
        self.gamma = self.config.get('gamma', 0.99)
        self.gae_lambda = self.config.get('gae_lambda', 0.95)
        self.lr = self.config.get('lr', 3e-4)
        self.clip_ratio = self.config.get('clip_ratio', 0.2)
        self.entropy_coef = self.config.get('entropy_coef', 0.01)
        self.value_coef = self.config.get('value_coef', 0.5)
        self.max_grad_norm = self.config.get('max_grad_norm', 0.5)

        # Buffer
        self.buffer_size = self.config.get('buffer_size', 2048)
        self.batch_size = self.config.get('batch_size', 64)
        self.n_epochs = self.config.get('n_epochs', 10)

        # Logging
        self.training_step = 0
        self.episode_rewards = deque(maxlen=100)

    @abstractmethod
    def select_action(
        self,
        observations: Dict[str, np.ndarray],
        deterministic: bool = False
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, float]]:
        """
        Select actions for all agents.

        Args:
            observations: Dictionary mapping agent_id to observation
            deterministic: If True, use mean action

        Returns:
            actions, log_probs, values
        """
        pass

    @abstractmethod
    def update(self) -> Dict[str, float]:
        """
        Update policy using collected experience.

        Returns:
            Dictionary of training metrics
        """
        pass

    def store_transition(
        self,
        obs: Dict[str, np.ndarray],
        actions: Dict[str, np.ndarray],
        rewards: Dict[str, float],
        values: Dict[str, float],
        log_probs: Dict[str, float],
        dones: Dict[str, bool]
    ):
        """Store transition in buffer."""
        self.buffer.add(obs, actions, rewards, values, log_probs, dones, self.agent_ids)

    def save(self, path: str):
        """Save model checkpoint."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'model_state_dict': self.get_state_dict(),
            'training_step': self.training_step,
            'config': self.config
        }, path)

    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.set_state_dict(checkpoint['model_state_dict'])
        self.training_step = checkpoint['training_step']

    @abstractmethod
    def get_state_dict(self) -> Dict:
        """Get model state dictionary."""
        pass

    @abstractmethod
    def set_state_dict(self, state_dict: Dict):
        """Set model state dictionary."""
        pass
