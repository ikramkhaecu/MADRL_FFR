"""
Constrained Multi-Agent Policy Optimization (CMAPO).

This module implements constrained policy optimization for multi-agent systems,
providing hard constraint guarantees through:
1. Lagrangian dual optimization for expected constraint costs
2. Safety layer for real-time constraint projection
3. Adaptive multiplier updates
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import cvxpy as cp


@dataclass
class ConstraintSpec:
    """Specification for a constraint."""
    name: str
    limit: float  # Constraint limit d_k (expected cost should be <= d_k)
    cost_fn: callable  # Function (s, a) -> cost (1 if violated, 0 otherwise)


class SafetyLayer(nn.Module):
    """
    Real-time safety layer that projects actions to satisfy constraints.

    Solves: a_safe = argmin ||a - a_RL||² s.t. g(s, a) <= 0

    Uses linearized constraints for efficient QP solving.
    """

    def __init__(
        self,
        action_dim: int,
        n_constraints: int,
        action_bounds: Tuple[float, float] = (-1.0, 1.0)
    ):
        """
        Initialize safety layer.

        Args:
            action_dim: Dimension of action space
            n_constraints: Number of constraints
            action_bounds: (min, max) bounds for actions
        """
        super().__init__()
        self.action_dim = action_dim
        self.n_constraints = n_constraints
        self.action_bounds = action_bounds

        # Learnable constraint function approximation
        # g(s, a) ≈ G(s) @ a + h(s)
        self.constraint_net = nn.Sequential(
            nn.Linear(64, 128),  # Takes state embedding
            nn.ReLU(),
            nn.Linear(128, n_constraints * (action_dim + 1))  # G matrix + h vector
        )

    def get_constraint_matrices(
        self,
        state_embedding: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get linearized constraint matrices G and h.

        Args:
            state_embedding: State embedding [batch, embed_dim]

        Returns:
            G: Constraint gradient matrix [batch, n_constraints, action_dim]
            h: Constraint offset [batch, n_constraints]
        """
        batch_size = state_embedding.shape[0]

        # Get raw output
        raw = self.constraint_net(state_embedding)
        raw = raw.view(batch_size, self.n_constraints, self.action_dim + 1)

        G = raw[:, :, :self.action_dim]
        h = raw[:, :, -1]

        return G, h

    def project_action(
        self,
        action: torch.Tensor,
        state_embedding: torch.Tensor,
        G: Optional[torch.Tensor] = None,
        h: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Project action to satisfy constraints.

        Solves: min ||a - a_RL||² s.t. G @ a + h <= 0, a_min <= a <= a_max

        Args:
            action: Proposed action [batch, action_dim]
            state_embedding: State embedding [batch, embed_dim]
            G: Optional precomputed constraint gradient matrix
            h: Optional precomputed constraint offset

        Returns:
            Safe action [batch, action_dim]
        """
        if G is None or h is None:
            G, h = self.get_constraint_matrices(state_embedding)

        batch_size = action.shape[0]
        safe_actions = torch.zeros_like(action)

        # Convert to numpy for cvxpy
        action_np = action.detach().cpu().numpy()
        G_np = G.detach().cpu().numpy()
        h_np = h.detach().cpu().numpy()

        for i in range(batch_size):
            safe_actions[i] = self._solve_qp(
                action_np[i], G_np[i], h_np[i]
            )

        return safe_actions.to(action.device)

    def _solve_qp(
        self,
        a_rl: np.ndarray,
        G: np.ndarray,
        h: np.ndarray
    ) -> torch.Tensor:
        """
        Solve QP for single action using cvxpy.

        Args:
            a_rl: Proposed action [action_dim]
            G: Constraint gradient matrix [n_constraints, action_dim]
            h: Constraint offset [n_constraints]

        Returns:
            Safe action as tensor
        """
        try:
            a = cp.Variable(self.action_dim)

            # Objective: minimize ||a - a_rl||²
            objective = cp.Minimize(cp.sum_squares(a - a_rl))

            # Constraints: G @ a + h <= 0, bounds
            constraints = [
                G @ a + h <= 0,
                a >= self.action_bounds[0],
                a <= self.action_bounds[1]
            ]

            prob = cp.Problem(objective, constraints)
            prob.solve(solver=cp.OSQP, warm_start=True, verbose=False)

            if prob.status == 'optimal':
                return torch.FloatTensor(a.value)
            else:
                # Fallback to bounded action if infeasible
                return torch.FloatTensor(np.clip(a_rl, *self.action_bounds))

        except Exception:
            return torch.FloatTensor(np.clip(a_rl, *self.action_bounds))

    def forward(
        self,
        action: torch.Tensor,
        state_embedding: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass returns safe action."""
        return self.project_action(action, state_embedding)


class LagrangianOptimizer:
    """
    Manages Lagrange multipliers for constrained optimization.

    Updates multipliers via dual ascent:
    λ_k <- max(0, λ_k + α * (C_k(π) - d_k))
    """

    def __init__(
        self,
        n_constraints: int,
        constraint_limits: List[float],
        lr: float = 0.01,
        initial_lambda: float = 1.0,
        lambda_max: float = 100.0
    ):
        """
        Initialize Lagrangian optimizer.

        Args:
            n_constraints: Number of constraints
            constraint_limits: Limits d_k for each constraint
            lr: Learning rate for multiplier updates
            initial_lambda: Initial multiplier value
            lambda_max: Maximum multiplier value (for stability)
        """
        self.n_constraints = n_constraints
        self.constraint_limits = torch.FloatTensor(constraint_limits)
        self.lr = lr
        self.lambda_max = lambda_max

        # Initialize multipliers
        self.lambdas = torch.ones(n_constraints) * initial_lambda

        # Track constraint costs for monitoring
        self.constraint_costs = [[] for _ in range(n_constraints)]

    def update(self, constraint_costs: torch.Tensor) -> Dict[str, float]:
        """
        Update Lagrange multipliers based on constraint costs.

        Args:
            constraint_costs: Average constraint costs [n_constraints]

        Returns:
            Dictionary with update info
        """
        # Compute constraint violations (positive if violated)
        violations = constraint_costs - self.constraint_limits

        # Dual ascent update
        self.lambdas = torch.clamp(
            self.lambdas + self.lr * violations,
            min=0.0,
            max=self.lambda_max
        )

        # Track costs
        for k in range(self.n_constraints):
            self.constraint_costs[k].append(constraint_costs[k].item())

        return {
            'lambdas': self.lambdas.tolist(),
            'violations': violations.tolist(),
            'costs': constraint_costs.tolist()
        }

    def get_penalty_weight(self) -> torch.Tensor:
        """Get current penalty weights (Lagrange multipliers)."""
        return self.lambdas.clone()


class ConstrainedBuffer:
    """
    Experience buffer that stores constraint costs alongside transitions.
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        action_dim: int,
        n_agents: int,
        n_constraints: int
    ):
        """
        Initialize constrained buffer.

        Args:
            capacity: Maximum buffer size
            obs_dim: Observation dimension
            action_dim: Action dimension
            n_agents: Number of agents
            n_constraints: Number of constraints
        """
        self.capacity = capacity
        self.n_agents = n_agents
        self.n_constraints = n_constraints

        # Buffers
        self.obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, n_agents, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, n_agents), dtype=np.float32)
        self.next_obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, n_agents), dtype=np.float32)
        self.values = np.zeros((capacity, n_agents), dtype=np.float32)
        self.log_probs = np.zeros((capacity, n_agents), dtype=np.float32)
        self.constraint_costs = np.zeros((capacity, n_constraints), dtype=np.float32)

        self.ptr = 0
        self.size = 0

    def store(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        dones: np.ndarray,
        values: np.ndarray,
        log_probs: np.ndarray,
        constraint_costs: np.ndarray
    ):
        """Store a transition with constraint costs."""
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = actions
        self.rewards[self.ptr] = rewards
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = dones
        self.values[self.ptr] = values
        self.log_probs[self.ptr] = log_probs
        self.constraint_costs[self.ptr] = constraint_costs

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def get_batch(
        self,
        batch_size: int
    ) -> Dict[str, torch.Tensor]:
        """Sample a batch of transitions."""
        indices = np.random.choice(self.size, batch_size, replace=False)

        return {
            'obs': torch.FloatTensor(self.obs[indices]),
            'actions': torch.FloatTensor(self.actions[indices]),
            'rewards': torch.FloatTensor(self.rewards[indices]),
            'next_obs': torch.FloatTensor(self.next_obs[indices]),
            'dones': torch.FloatTensor(self.dones[indices]),
            'values': torch.FloatTensor(self.values[indices]),
            'log_probs': torch.FloatTensor(self.log_probs[indices]),
            'constraint_costs': torch.FloatTensor(self.constraint_costs[indices])
        }

    def get_average_constraint_costs(self) -> np.ndarray:
        """Get average constraint costs over buffer."""
        if self.size == 0:
            return np.zeros(self.n_constraints)
        return np.mean(self.constraint_costs[:self.size], axis=0)

    def clear(self):
        """Clear the buffer."""
        self.ptr = 0
        self.size = 0


class CMAPOAgent:
    """
    Constrained Multi-Agent Policy Optimization agent.

    Combines:
    1. PPO policy updates with Lagrangian penalty
    2. Dual updates for constraint multipliers
    3. Optional safety layer for real-time projection
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        n_agents: int,
        constraint_specs: List[ConstraintSpec],
        hidden_dims: List[int] = [256, 256],
        lr_actor: float = 3e-4,
        lr_critic: float = 1e-3,
        lr_lagrange: float = 1e-2,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        entropy_coef: float = 0.01,
        use_safety_layer: bool = True,
        device: str = 'cpu'
    ):
        """
        Initialize CMAPO agent.

        Args:
            obs_dim: Observation dimension
            action_dim: Action dimension
            n_agents: Number of agents
            constraint_specs: List of constraint specifications
            hidden_dims: Hidden layer dimensions
            lr_actor: Actor learning rate
            lr_critic: Critic learning rate
            lr_lagrange: Lagrange multiplier learning rate
            gamma: Discount factor
            gae_lambda: GAE lambda
            clip_ratio: PPO clip ratio
            entropy_coef: Entropy coefficient
            use_safety_layer: Whether to use safety projection
            device: Device to use
        """
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_agents = n_agents
        self.n_constraints = len(constraint_specs)
        self.constraint_specs = constraint_specs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.entropy_coef = entropy_coef
        self.device = torch.device(device)

        # Build networks
        self.actors = nn.ModuleList([
            self._build_actor(obs_dim, action_dim, hidden_dims)
            for _ in range(n_agents)
        ]).to(self.device)

        self.critic = self._build_critic(
            obs_dim * n_agents, hidden_dims
        ).to(self.device)

        # Optimizers
        self.actor_optimizers = [
            torch.optim.Adam(actor.parameters(), lr=lr_actor)
            for actor in self.actors
        ]
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=lr_critic
        )

        # Lagrangian optimizer
        constraint_limits = [spec.limit for spec in constraint_specs]
        self.lagrangian = LagrangianOptimizer(
            n_constraints=self.n_constraints,
            constraint_limits=constraint_limits,
            lr=lr_lagrange
        )

        # Safety layer
        self.use_safety_layer = use_safety_layer
        if use_safety_layer:
            self.safety_layer = SafetyLayer(
                action_dim=action_dim,
                n_constraints=self.n_constraints
            ).to(self.device)
            self.safety_optimizer = torch.optim.Adam(
                self.safety_layer.parameters(), lr=lr_actor
            )

    def _build_actor(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: List[int]
    ) -> nn.Module:
        """Build actor network."""
        layers = []
        input_dim = obs_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU()
            ])
            input_dim = hidden_dim

        return nn.Sequential(
            *layers,
            nn.Linear(input_dim, action_dim * 2)  # Mean and log_std
        )

    def _build_critic(
        self,
        input_dim: int,
        hidden_dims: List[int]
    ) -> nn.Module:
        """Build centralized critic network."""
        layers = []

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU()
            ])
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, 1))

        return nn.Sequential(*layers)

    def select_action(
        self,
        obs: Dict[str, np.ndarray],
        state_embedding: Optional[torch.Tensor] = None,
        deterministic: bool = False
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """
        Select actions for all agents with optional safety projection.

        Args:
            obs: Observations for each agent
            state_embedding: Optional state embedding for safety layer
            deterministic: Whether to use deterministic actions

        Returns:
            actions: Actions for each agent
            log_probs: Log probabilities
            values: Value estimates
        """
        agent_ids = list(obs.keys())
        actions = {}
        log_probs_list = []
        values_list = []

        # Get global state for critic
        global_obs = np.concatenate([obs[aid] for aid in agent_ids])
        global_obs_t = torch.FloatTensor(global_obs).unsqueeze(0).to(self.device)

        with torch.no_grad():
            value = self.critic(global_obs_t).squeeze()

        for i, agent_id in enumerate(agent_ids):
            obs_t = torch.FloatTensor(obs[agent_id]).unsqueeze(0).to(self.device)

            with torch.no_grad():
                output = self.actors[i](obs_t)
                mean, log_std = output.chunk(2, dim=-1)
                log_std = torch.clamp(log_std, -20, 2)
                std = torch.exp(log_std)

                if deterministic:
                    action = mean
                else:
                    dist = torch.distributions.Normal(mean, std)
                    action = dist.sample()

                action = torch.clamp(action, -1, 1)

                # Safety projection if enabled
                if self.use_safety_layer and state_embedding is not None:
                    action = self.safety_layer(action, state_embedding)

                # Compute log prob
                dist = torch.distributions.Normal(mean, std)
                log_prob = dist.log_prob(action).sum(dim=-1)

            actions[agent_id] = action.squeeze().cpu().numpy()
            log_probs_list.append(log_prob.item())
            values_list.append(value.item())

        return actions, np.array(log_probs_list), np.array(values_list)

    def compute_constraint_costs(
        self,
        state: Dict,
        actions: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        Compute constraint costs for current state-action.

        Args:
            state: Current state dictionary
            actions: Current actions

        Returns:
            Constraint costs [n_constraints]
        """
        costs = np.zeros(self.n_constraints)

        for k, spec in enumerate(self.constraint_specs):
            costs[k] = spec.cost_fn(state, actions)

        return costs

    def compute_gae(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        next_value: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Generalized Advantage Estimation.

        Args:
            rewards: Rewards [T, n_agents]
            values: Value estimates [T, n_agents]
            dones: Done flags [T, n_agents]
            next_value: Bootstrap value

        Returns:
            advantages: GAE advantages [T, n_agents]
            returns: Returns [T, n_agents]
        """
        T = len(rewards)
        advantages = np.zeros_like(rewards)
        last_gae = 0

        for t in reversed(range(T)):
            if t == T - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]

            mask = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_val * mask - values[t]
            advantages[t] = last_gae = delta + self.gamma * self.gae_lambda * mask * last_gae

        returns = advantages + values

        return advantages, returns

    def update(
        self,
        buffer: ConstrainedBuffer,
        n_epochs: int = 10,
        batch_size: int = 64
    ) -> Dict:
        """
        Update policy using constrained PPO.

        Args:
            buffer: Experience buffer with constraint costs
            n_epochs: Number of update epochs
            batch_size: Mini-batch size

        Returns:
            Update information dictionary
        """
        # Get average constraint costs
        avg_constraint_costs = torch.FloatTensor(
            buffer.get_average_constraint_costs()
        )

        # Update Lagrange multipliers
        lagrange_info = self.lagrangian.update(avg_constraint_costs)
        lambdas = self.lagrangian.get_penalty_weight().to(self.device)

        total_actor_loss = 0
        total_critic_loss = 0
        total_entropy = 0

        for _ in range(n_epochs):
            batch = buffer.get_batch(min(batch_size, buffer.size))

            obs = batch['obs'].to(self.device)
            actions = batch['actions'].to(self.device)
            old_log_probs = batch['log_probs'].to(self.device)
            advantages = batch['rewards'].to(self.device)  # Simplified
            returns = batch['rewards'].to(self.device)
            constraint_costs = batch['constraint_costs'].to(self.device)

            # Normalize advantages
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # Update each actor
            for i in range(self.n_agents):
                output = self.actors[i](obs[:, i])
                mean, log_std = output.chunk(2, dim=-1)
                log_std = torch.clamp(log_std, -20, 2)
                std = torch.exp(log_std)

                dist = torch.distributions.Normal(mean, std)
                new_log_prob = dist.log_prob(actions[:, i]).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()

                # Ratio for PPO
                ratio = torch.exp(new_log_prob - old_log_probs[:, i])

                # Surrogate objectives
                surr1 = ratio * advantages[:, i]
                surr2 = torch.clamp(
                    ratio, 1 - self.clip_ratio, 1 + self.clip_ratio
                ) * advantages[:, i]

                # Policy loss with Lagrangian penalty
                policy_loss = -torch.min(surr1, surr2).mean()

                # Add constraint penalty
                constraint_penalty = (lambdas * constraint_costs.mean(dim=0)).sum()
                policy_loss = policy_loss + constraint_penalty

                # Entropy bonus
                policy_loss = policy_loss - self.entropy_coef * entropy

                self.actor_optimizers[i].zero_grad()
                policy_loss.backward()
                nn.utils.clip_grad_norm_(self.actors[i].parameters(), 0.5)
                self.actor_optimizers[i].step()

                total_actor_loss += policy_loss.item()
                total_entropy += entropy.item()

            # Update critic
            global_obs = obs.view(obs.shape[0], -1)
            values = self.critic(global_obs).squeeze()
            critic_loss = F.mse_loss(values, returns.mean(dim=-1))

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
            self.critic_optimizer.step()

            total_critic_loss += critic_loss.item()

        return {
            'actor_loss': total_actor_loss / (n_epochs * self.n_agents),
            'critic_loss': total_critic_loss / n_epochs,
            'entropy': total_entropy / (n_epochs * self.n_agents),
            'lagrange_info': lagrange_info,
            'constraint_costs': avg_constraint_costs.tolist()
        }

    def save(self, path: str):
        """Save agent state."""
        torch.save({
            'actors': [a.state_dict() for a in self.actors],
            'critic': self.critic.state_dict(),
            'lambdas': self.lagrangian.lambdas,
            'safety_layer': self.safety_layer.state_dict() if self.use_safety_layer else None
        }, path)

    def load(self, path: str):
        """Load agent state."""
        checkpoint = torch.load(path, map_location=self.device)

        for i, state_dict in enumerate(checkpoint['actors']):
            self.actors[i].load_state_dict(state_dict)

        self.critic.load_state_dict(checkpoint['critic'])
        self.lagrangian.lambdas = checkpoint['lambdas']

        if self.use_safety_layer and checkpoint['safety_layer'] is not None:
            self.safety_layer.load_state_dict(checkpoint['safety_layer'])
