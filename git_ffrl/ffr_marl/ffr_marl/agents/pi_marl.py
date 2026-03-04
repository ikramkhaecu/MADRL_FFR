"""
PI-MARL: Physics-Informed Multi-Agent Reinforcement Learning.

This is the main agent class that integrates all novel components:
1. Physics-Informed Graph Neural Network (PI-GNN)
2. Spectral Reward Shaping
3. Constrained Multi-Agent Policy Optimization (CMAPO)
4. Electrical-Distance Attention for Credit Assignment
5. Hierarchical Multi-Timescale Control
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import deque

from ffr_marl.models.pi_gnn import PIGNNEncoder, build_power_system_graph
from ffr_marl.rewards.spectral_reward import SpectralReward, ConstraintCost
from ffr_marl.agents.cmapo import CMAPOAgent, ConstraintSpec, LagrangianOptimizer


class HierarchicalPolicy(nn.Module):
    """
    Hierarchical policy with strategic and tactical levels.

    Strategic level: Selects coordination modes, operates at slower timescale
    Tactical level: Fast FFR control actions
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        strategic_dim: int = 4,  # Number of coordination modes
        hidden_dim: int = 256
    ):
        super().__init__()
        self.action_dim = action_dim
        self.strategic_dim = strategic_dim

        # Strategic policy (slow timescale)
        self.strategic_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, strategic_dim)
        )

        # Tactical policy (fast timescale)
        # Takes state + strategic command
        self.tactical_net = nn.Sequential(
            nn.Linear(state_dim + strategic_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim * 2)  # mean and log_std
        )

        # Strategic update interval
        self.strategic_interval = 100
        self.step_count = 0
        self.current_strategy = None

    def forward(
        self,
        state: torch.Tensor,
        force_strategic_update: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through hierarchical policy.

        Args:
            state: State tensor [batch, state_dim]
            force_strategic_update: Force update of strategic policy

        Returns:
            action_mean: Action mean [batch, action_dim]
            action_std: Action std [batch, action_dim]
            strategy: Strategy logits [batch, strategic_dim]
        """
        # Update strategic policy if needed
        if force_strategic_update or self.step_count % self.strategic_interval == 0:
            strategy_logits = self.strategic_net(state)
            self.current_strategy = F.softmax(strategy_logits, dim=-1)
        else:
            strategy_logits = None

        self.step_count += 1

        # Tactical policy conditioned on strategy
        tactical_input = torch.cat([state, self.current_strategy], dim=-1)
        output = self.tactical_net(tactical_input)
        mean, log_std = output.chunk(2, dim=-1)
        log_std = torch.clamp(log_std, -20, 2)
        std = torch.exp(log_std)

        return mean, std, self.current_strategy

    def reset(self):
        """Reset hierarchical state."""
        self.step_count = 0
        self.current_strategy = None


class PIGNNCritic(nn.Module):
    """
    Centralized critic using PI-GNN for state encoding.
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        n_agents: int,
        hidden_dim: int = 128,
        gnn_layers: int = 3
    ):
        super().__init__()
        self.n_agents = n_agents

        # PI-GNN encoder
        self.encoder = PIGNNEncoder(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            num_gnn_layers=gnn_layers
        )

        # Value head
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        V: Optional[torch.Tensor] = None,
        theta: Optional[torch.Tensor] = None,
        Z_bus: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute state value using PI-GNN encoding.

        Returns:
            State value [batch]
        """
        _, global_embed, _ = self.encoder(
            node_features, edge_index, edge_attr, V, theta, Z_bus
        )
        return self.value_head(global_embed).squeeze(-1)


class PIGNNActor(nn.Module):
    """
    Decentralized actor using PI-GNN node embeddings.
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        gnn_layers: int = 3
    ):
        super().__init__()
        self.action_dim = action_dim

        # PI-GNN encoder (shared)
        self.encoder = PIGNNEncoder(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            num_gnn_layers=gnn_layers
        )

        # Policy head (per-node)
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim * 2)  # mean and log_std
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        agent_indices: List[int],
        V: Optional[torch.Tensor] = None,
        theta: Optional[torch.Tensor] = None,
        Z_bus: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute actions for specified agent nodes.

        Args:
            node_features: Node features [batch, num_nodes, node_dim]
            edge_index: Edge connectivity [2, num_edges]
            edge_attr: Edge attributes [num_edges, edge_dim]
            agent_indices: Indices of agent nodes in the graph
            V, theta, Z_bus: Optional power system state

        Returns:
            mean: Action means [batch, n_agents, action_dim]
            std: Action stds [batch, n_agents, action_dim]
            attention: Attention weights [batch, n_heads, n_nodes, n_nodes]
        """
        node_embeds, _, attn = self.encoder(
            node_features, edge_index, edge_attr, V, theta, Z_bus
        )

        # Extract agent node embeddings
        agent_embeds = node_embeds[:, agent_indices, :]  # [batch, n_agents, hidden]

        # Policy output
        output = self.policy_head(agent_embeds)
        mean, log_std = output.chunk(2, dim=-1)
        log_std = torch.clamp(log_std, -20, 2)
        std = torch.exp(log_std)

        return mean, std, attn


class PIMARL:
    """
    Complete PI-MARL agent integrating all components.
    """

    def __init__(
        self,
        n_buses: int,
        n_agents: int,
        agent_bus_indices: List[int],
        node_dim: int = 7,
        edge_dim: int = 4,
        action_dim: int = 4,
        hidden_dim: int = 128,
        gnn_layers: int = 3,
        lr_actor: float = 3e-4,
        lr_critic: float = 1e-3,
        lr_lagrange: float = 1e-2,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        entropy_coef: float = 0.01,
        spectral_buffer_size: int = 200,
        use_hierarchical: bool = True,
        use_safety_layer: bool = True,
        device: str = 'cpu'
    ):
        """
        Initialize PI-MARL agent.

        Args:
            n_buses: Number of buses in power system
            n_agents: Number of controllable agents
            agent_bus_indices: Bus indices where agents are located
            node_dim: Node feature dimension
            edge_dim: Edge feature dimension
            action_dim: Action dimension per agent
            hidden_dim: Hidden layer dimension
            gnn_layers: Number of GNN layers
            lr_actor: Actor learning rate
            lr_critic: Critic learning rate
            lr_lagrange: Lagrange multiplier learning rate
            gamma: Discount factor
            gae_lambda: GAE lambda
            clip_ratio: PPO clip ratio
            entropy_coef: Entropy coefficient
            spectral_buffer_size: Buffer size for spectral analysis
            use_hierarchical: Use hierarchical policy
            use_safety_layer: Use safety projection layer
            device: Computation device
        """
        self.n_buses = n_buses
        self.n_agents = n_agents
        self.agent_bus_indices = agent_bus_indices
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.entropy_coef = entropy_coef
        self.device = torch.device(device)

        # PI-GNN Actor
        self.actor = PIGNNActor(
            node_dim=node_dim,
            edge_dim=edge_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            gnn_layers=gnn_layers
        ).to(self.device)

        # PI-GNN Critic
        self.critic = PIGNNCritic(
            node_dim=node_dim,
            edge_dim=edge_dim,
            n_agents=n_agents,
            hidden_dim=hidden_dim,
            gnn_layers=gnn_layers
        ).to(self.device)

        # Hierarchical policy wrapper (optional)
        self.use_hierarchical = use_hierarchical
        if use_hierarchical:
            self.hierarchical = HierarchicalPolicy(
                state_dim=hidden_dim,
                action_dim=action_dim,
                hidden_dim=hidden_dim
            ).to(self.device)

        # Optimizers
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=lr_actor
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=lr_critic
        )
        if use_hierarchical:
            self.hier_optimizer = torch.optim.Adam(
                self.hierarchical.parameters(), lr=lr_actor
            )

        # Constraint specifications for frequency control
        self.constraint_specs = [
            ConstraintSpec(
                name='under_frequency',
                limit=0.01,  # Allow 1% violation rate
                cost_fn=lambda s, a: 1.0 if s.get('frequency', 50.0) < 49.5 else 0.0
            ),
            ConstraintSpec(
                name='over_frequency',
                limit=0.01,
                cost_fn=lambda s, a: 1.0 if s.get('frequency', 50.0) > 50.5 else 0.0
            ),
            ConstraintSpec(
                name='rocof',
                limit=0.01,
                cost_fn=lambda s, a: 1.0 if abs(s.get('rocof', 0.0)) > 1.0 else 0.0
            )
        ]

        # Lagrangian optimizer for constraints
        self.lagrangian = LagrangianOptimizer(
            n_constraints=len(self.constraint_specs),
            constraint_limits=[spec.limit for spec in self.constraint_specs],
            lr=lr_lagrange
        )

        # Spectral reward function
        self.spectral_reward = SpectralReward(
            buffer_size=spectral_buffer_size,
            weights={
                'damping': 5.0,
                'oscillation': -10.0,
                'h_infinity': -2.0,
                'lyapunov': 1.0,
                'base': 1.0
            }
        )

        # Constraint cost function
        self.constraint_cost = ConstraintCost(
            f_min=49.5,
            f_max=50.5,
            rocof_max=1.0
        )

        # Graph structure (set during first step)
        self.edge_index = None
        self.edge_attr = None
        self.Z_bus = None

        # Experience buffer
        self.buffer = PIBuffer(
            capacity=4096,
            n_buses=n_buses,
            n_agents=n_agents,
            node_dim=node_dim,
            action_dim=action_dim,
            n_constraints=len(self.constraint_specs)
        )

        # Training metrics
        self.training_step = 0
        self.episode_count = 0

    def set_graph_structure(
        self,
        edge_index: np.ndarray,
        edge_attr: np.ndarray,
        Z_bus: Optional[np.ndarray] = None
    ):
        """Set power system graph structure."""
        self.edge_index = torch.LongTensor(edge_index).to(self.device)
        self.edge_attr = torch.FloatTensor(edge_attr).to(self.device)
        if Z_bus is not None:
            self.Z_bus = torch.FloatTensor(Z_bus).to(self.device)

    def select_action(
        self,
        node_features: np.ndarray,
        V: Optional[np.ndarray] = None,
        theta: Optional[np.ndarray] = None,
        deterministic: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Select actions for all agents.

        Args:
            node_features: Node features [num_nodes, node_dim]
            V: Voltage magnitudes [num_nodes]
            theta: Voltage angles [num_nodes]
            deterministic: Use deterministic actions

        Returns:
            actions: Actions for each agent [n_agents, action_dim]
            log_probs: Log probabilities [n_agents]
            value: State value estimate
        """
        # Convert to tensors
        node_features_t = torch.FloatTensor(node_features).unsqueeze(0).to(self.device)
        V_t = torch.FloatTensor(V).unsqueeze(0).to(self.device) if V is not None else None
        theta_t = torch.FloatTensor(theta).unsqueeze(0).to(self.device) if theta is not None else None

        with torch.no_grad():
            # Get action distribution from PI-GNN actor
            mean, std, attn = self.actor(
                node_features_t, self.edge_index, self.edge_attr,
                self.agent_bus_indices, V_t, theta_t, self.Z_bus
            )

            # Sample actions
            if deterministic:
                actions = mean
            else:
                dist = torch.distributions.Normal(mean, std)
                actions = dist.sample()

            actions = torch.clamp(actions, -1, 1)

            # Compute log probs
            dist = torch.distributions.Normal(mean, std)
            log_probs = dist.log_prob(actions).sum(dim=-1)

            # Get state value
            value = self.critic(
                node_features_t, self.edge_index, self.edge_attr,
                V_t, theta_t, self.Z_bus
            )

        return (
            actions.squeeze(0).cpu().numpy(),
            log_probs.squeeze(0).cpu().numpy(),
            value.item()
        )

    def compute_reward(
        self,
        frequency: float,
        rocof: float,
        power_error: float = 0.0
    ) -> Tuple[float, Dict]:
        """
        Compute spectral reward.

        Args:
            frequency: Current system frequency
            rocof: Current RoCoF
            power_error: Power tracking error

        Returns:
            Total reward and info dictionary
        """
        return self.spectral_reward.compute_total_reward(
            frequency=frequency,
            rocof=rocof,
            power_error=power_error
        )

    def compute_constraints(
        self,
        frequency: float,
        rocof: float,
        power: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Compute constraint costs.

        Args:
            frequency: Current frequency
            rocof: Current RoCoF
            power: Agent powers

        Returns:
            Dictionary of constraint costs
        """
        return self.constraint_cost.compute(frequency, rocof, power)

    def store_transition(
        self,
        node_features: np.ndarray,
        actions: np.ndarray,
        reward: float,
        value: float,
        log_probs: np.ndarray,
        done: bool,
        constraint_costs: Dict[str, float]
    ):
        """Store transition in buffer."""
        costs_array = np.array([
            constraint_costs.get('under_frequency', 0.0),
            constraint_costs.get('over_frequency', 0.0),
            constraint_costs.get('rocof', 0.0)
        ])

        self.buffer.store(
            node_features=node_features,
            actions=actions,
            reward=reward,
            value=value,
            log_probs=log_probs,
            done=done,
            constraint_costs=costs_array
        )

    def update(self, n_epochs: int = 10, batch_size: int = 64) -> Dict:
        """
        Update policy using PI-MARL algorithm.

        Args:
            n_epochs: Number of update epochs
            batch_size: Mini-batch size

        Returns:
            Update info dictionary
        """
        if self.buffer.size < batch_size:
            return {}

        # Get average constraint costs and update Lagrange multipliers
        avg_costs = torch.FloatTensor(self.buffer.get_average_constraint_costs())
        lagrange_info = self.lagrangian.update(avg_costs)
        lambdas = self.lagrangian.get_penalty_weight().to(self.device)

        total_actor_loss = 0
        total_critic_loss = 0
        total_entropy = 0

        for _ in range(n_epochs):
            batch = self.buffer.get_batch(batch_size)

            node_features = batch['node_features'].to(self.device)
            actions = batch['actions'].to(self.device)
            old_log_probs = batch['log_probs'].to(self.device)
            returns = batch['returns'].to(self.device)
            advantages = batch['advantages'].to(self.device)
            constraint_costs = batch['constraint_costs'].to(self.device)

            # Normalize advantages
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # Actor update
            mean, std, _ = self.actor(
                node_features, self.edge_index, self.edge_attr,
                self.agent_bus_indices
            )

            dist = torch.distributions.Normal(mean, std)
            new_log_probs = dist.log_prob(actions).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1).mean()

            # PPO ratio
            ratio = torch.exp(new_log_probs - old_log_probs)

            # Clipped surrogate objective
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # Add constraint penalty
            constraint_penalty = (lambdas * constraint_costs.mean(dim=0)).sum()
            policy_loss = policy_loss + constraint_penalty

            # Entropy bonus
            policy_loss = policy_loss - self.entropy_coef * entropy

            self.actor_optimizer.zero_grad()
            policy_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
            self.actor_optimizer.step()

            # Critic update
            values = self.critic(node_features, self.edge_index, self.edge_attr)
            critic_loss = F.mse_loss(values, returns)

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
            self.critic_optimizer.step()

            total_actor_loss += policy_loss.item()
            total_critic_loss += critic_loss.item()
            total_entropy += entropy.item()

        self.training_step += 1

        return {
            'actor_loss': total_actor_loss / n_epochs,
            'critic_loss': total_critic_loss / n_epochs,
            'entropy': total_entropy / n_epochs,
            'lagrange_info': lagrange_info,
            'constraint_costs': avg_costs.tolist()
        }

    def reset(self):
        """Reset agent state for new episode."""
        self.spectral_reward.reset()
        self.actor.encoder.pi_gnn.reset_hidden()
        if self.use_hierarchical:
            self.hierarchical.reset()
        self.episode_count += 1

    def save(self, path: str):
        """Save agent state."""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'hierarchical': self.hierarchical.state_dict() if self.use_hierarchical else None,
            'lambdas': self.lagrangian.lambdas,
            'training_step': self.training_step,
            'episode_count': self.episode_count
        }, path)

    def load(self, path: str):
        """Load agent state."""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        if self.use_hierarchical and checkpoint['hierarchical'] is not None:
            self.hierarchical.load_state_dict(checkpoint['hierarchical'])
        self.lagrangian.lambdas = checkpoint['lambdas']
        self.training_step = checkpoint['training_step']
        self.episode_count = checkpoint['episode_count']


class PIBuffer:
    """Experience buffer for PI-MARL."""

    def __init__(
        self,
        capacity: int,
        n_buses: int,
        n_agents: int,
        node_dim: int,
        action_dim: int,
        n_constraints: int
    ):
        self.capacity = capacity
        self.n_buses = n_buses
        self.n_agents = n_agents

        # Buffers
        self.node_features = np.zeros((capacity, n_buses, node_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, n_agents, action_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.values = np.zeros(capacity, dtype=np.float32)
        self.log_probs = np.zeros((capacity, n_agents), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.constraint_costs = np.zeros((capacity, n_constraints), dtype=np.float32)

        self.ptr = 0
        self.size = 0
        self.episode_start = 0

    def store(
        self,
        node_features: np.ndarray,
        actions: np.ndarray,
        reward: float,
        value: float,
        log_probs: np.ndarray,
        done: bool,
        constraint_costs: np.ndarray
    ):
        """Store transition."""
        self.node_features[self.ptr] = node_features
        self.actions[self.ptr] = actions
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_probs
        self.dones[self.ptr] = float(done)
        self.constraint_costs[self.ptr] = constraint_costs

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def compute_returns_and_advantages(
        self,
        gamma: float = 0.99,
        gae_lambda: float = 0.95
    ):
        """Compute returns and GAE advantages."""
        self._returns = np.zeros(self.size, dtype=np.float32)
        self._advantages = np.zeros(self.size, dtype=np.float32)

        last_gae = 0
        for t in reversed(range(self.size)):
            if t == self.size - 1:
                next_value = 0
                next_done = 1
            else:
                next_value = self.values[t + 1]
                next_done = self.dones[t + 1]

            delta = self.rewards[t] + gamma * next_value * (1 - self.dones[t]) - self.values[t]
            self._advantages[t] = last_gae = delta + gamma * gae_lambda * (1 - self.dones[t]) * last_gae

        self._returns = self._advantages + self.values[:self.size]

    def get_batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Sample batch."""
        self.compute_returns_and_advantages()
        indices = np.random.choice(self.size, min(batch_size, self.size), replace=False)

        return {
            'node_features': torch.FloatTensor(self.node_features[indices]),
            'actions': torch.FloatTensor(self.actions[indices]),
            'rewards': torch.FloatTensor(self.rewards[indices]),
            'values': torch.FloatTensor(self.values[indices]),
            'log_probs': torch.FloatTensor(self.log_probs[indices]),
            'returns': torch.FloatTensor(self._returns[indices]),
            'advantages': torch.FloatTensor(self._advantages[indices]),
            'constraint_costs': torch.FloatTensor(self.constraint_costs[indices])
        }

    def get_average_constraint_costs(self) -> np.ndarray:
        """Get average constraint costs."""
        if self.size == 0:
            return np.zeros(self.constraint_costs.shape[1])
        return np.mean(self.constraint_costs[:self.size], axis=0)

    def clear(self):
        """Clear buffer."""
        self.ptr = 0
        self.size = 0
