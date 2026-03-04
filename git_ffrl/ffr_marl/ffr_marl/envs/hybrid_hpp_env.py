"""
Hybrid Power Plant Environment for Multi-Agent Reinforcement Learning.

This environment simulates a hybrid power plant with PV, Wind, and ESS
agents providing Fast Frequency Response (FFR) services.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, List, Optional, Tuple, Any
from collections import deque

from ffr_marl.envs.gfmi_dynamics import GFMIDynamics, GFMIParameters


class HybridPowerPlantEnv(gym.Env):
    """
    Multi-agent environment for FFR control in hybrid power plants.

    Agents:
        - PV: Solar photovoltaic with curtailment capability
        - Wind: Wind turbine with reserve margin
        - ESS: Battery energy storage system

    The environment simulates frequency disturbances and agents must
    coordinate to provide fast frequency response while minimizing costs.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(
        self,
        config: Optional[Dict] = None,
        render_mode: Optional[str] = None
    ):
        super().__init__()

        self.config = config or {}
        self.render_mode = render_mode

        # Environment parameters
        self.dt = self.config.get('dt', 0.1)  # Time step (seconds)
        self.episode_length = self.config.get('episode_length', 1000)
        self.f_nom = 50.0  # Nominal frequency (Hz)

        # Agent definitions
        self.agent_ids = ['pv', 'wind', 'ess']
        self.n_agents = len(self.agent_ids)

        # Create GFMI dynamics for each agent
        self._setup_agents()

        # Define action and observation spaces
        self._setup_spaces()

        # System state
        self.system_frequency = self.f_nom
        self.system_rocof = 0.0
        self.system_load = 100.0  # MW
        self.total_generation = 100.0  # MW

        # Disturbance state
        self.disturbance_active = False
        self.disturbance_magnitude = 0.0
        self.time_since_disturbance = 0.0

        # Memory buffers for trajectory-aware rewards
        self.freq_buffer = deque(maxlen=50)
        self.rocof_buffer = deque(maxlen=50)

        # Episode tracking
        self.current_step = 0
        self.episode_rewards = []

        # IEEE 2800-2022 success threshold
        self.f_nadir_threshold = self.config.get('f_nadir_threshold', 49.85)

        # Metrics tracking (aligned with paper evaluation metrics)
        self.metrics = {
            'frequency_nadir': self.f_nom,
            'rocof_max': 0.0,
            'frequency_deviation': 0.0,
            'settling_time': 0.0,
            'ffr_energy': 0.0,
            'ffr_response_time': 0.0,
            'power_cost': 0.0,
            'power_overshoot': 0.0,
            'success': True,  # f_nadir >= 49.85 Hz
        }

    def _setup_agents(self):
        """Initialize GFMI agents with their parameters."""
        self.agents: Dict[str, GFMIDynamics] = {}

        # PV agent parameters
        pv_params = GFMIParameters(
            p_rated=30.0,
            p_max=30.0,
            k_droop=0.04,
            j_virtual=4.0
        )
        self.agents['pv'] = GFMIDynamics('pv', 'pv', pv_params, self.dt)

        # Wind agent parameters
        wind_params = GFMIParameters(
            p_rated=40.0,
            p_max=40.0,
            k_droop=0.05,
            j_virtual=5.0
        )
        self.agents['wind'] = GFMIDynamics('wind', 'wind', wind_params, self.dt)

        # ESS agent parameters
        ess_params = GFMIParameters(
            p_rated=30.0,
            p_max=30.0,
            p_min=-30.0,  # Can charge
            k_droop=0.06,
            j_virtual=6.0,
            soc_min=0.1,
            soc_max=0.9
        )
        self.agents['ess'] = GFMIDynamics('ess', 'ess', ess_params, self.dt)

    def _setup_spaces(self):
        """Define action and observation spaces."""
        # Action space per agent: [k_droop, k_rocof, p_setpoint, j_virtual]
        self.action_dim = 4
        self.action_space = spaces.Dict({
            agent_id: spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(self.action_dim,),
                dtype=np.float32
            )
            for agent_id in self.agent_ids
        })

        # Observation space per agent
        # [freq_dev, rocof, p_out, p_avail, p_sch, soc, k_droop, k_rocof,
        #  sys_freq, sys_rocof, disturbance_flag, time_since_dist]
        self.obs_dim = 12
        self.observation_space = spaces.Dict({
            agent_id: spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.obs_dim,),
                dtype=np.float32
            )
            for agent_id in self.agent_ids
        })

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)

        # Reset agents
        for agent in self.agents.values():
            initial_soc = 0.5 if agent.agent_type == 'ess' else 0.0
            agent.reset(initial_soc)

        # Reset system state
        self.system_frequency = self.f_nom
        self.system_rocof = 0.0
        self.system_load = 100.0
        self.total_generation = 100.0

        # Reset disturbance state
        self.disturbance_active = False
        self.disturbance_magnitude = 0.0
        self.time_since_disturbance = 0.0

        # Clear buffers
        self.freq_buffer.clear()
        self.rocof_buffer.clear()
        self.freq_buffer.append(self.f_nom)
        self.rocof_buffer.append(0.0)

        # Reset episode tracking
        self.current_step = 0
        self.episode_rewards = []

        # Reset metrics
        self.metrics = {
            'frequency_nadir': self.f_nom,
            'rocof_max': 0.0,
            'frequency_deviation': 0.0,
            'settling_time': 0.0,
            'ffr_energy': 0.0,
            'ffr_response_time': 0.0,
            'power_cost': 0.0,
            'power_overshoot': 0.0,
            'success': True,
        }

        observations = self._get_observations()
        info = self._get_info()

        return observations, info

    def step(
        self,
        actions: Dict[str, np.ndarray]
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, bool], Dict[str, bool], Dict]:
        """
        Execute one environment step.

        Args:
            actions: Dictionary mapping agent_id to action array

        Returns:
            observations, rewards, terminated, truncated, info
        """
        self.current_step += 1

        # Apply actions to agents
        for agent_id, action in actions.items():
            action_dict = {
                'k_droop': float(action[0]),
                'k_rocof': float(action[1]),
                'p_setpoint': float(action[2]),
                'j_virtual': float(action[3])
            }
            self.agents[agent_id].set_action(action_dict)

        # Simulate disturbance (random or scheduled)
        self._apply_disturbance()

        # Update system dynamics
        self._update_system_dynamics()

        # Step each agent
        for agent in self.agents.values():
            agent.step(self.system_frequency, self.system_rocof)

        # Update buffers
        self.freq_buffer.append(self.system_frequency)
        self.rocof_buffer.append(self.system_rocof)

        # Update metrics
        self._update_metrics()

        # Compute rewards (memory-augmented)
        rewards = self._compute_rewards()

        # Get observations
        observations = self._get_observations()

        # Check termination
        terminated = {agent_id: False for agent_id in self.agent_ids}
        truncated = {agent_id: self.current_step >= self.episode_length
                     for agent_id in self.agent_ids}

        # Check for frequency violation (episode failure)
        if self.system_frequency < 49.0 or self.system_frequency > 51.0:
            terminated = {agent_id: True for agent_id in self.agent_ids}

        info = self._get_info()

        return observations, rewards, terminated, truncated, info

    def _apply_disturbance(self):
        """Apply frequency disturbance events."""
        # Schedule disturbance at specific time steps
        disturbance_schedule = {
            100: 0.10,   # 10% load increase
            300: 0.15,   # 15% load increase
            500: -0.10,  # 10% load decrease
            700: 0.20,   # 20% load increase (severe)
        }

        if self.current_step in disturbance_schedule:
            self.disturbance_active = True
            self.disturbance_magnitude = disturbance_schedule[self.current_step]
            self.time_since_disturbance = 0.0
            self.system_load *= (1 + self.disturbance_magnitude)

        # Random disturbances (optional)
        if self.config.get('random_disturbances', False):
            if np.random.random() < 0.001:  # 0.1% chance per step
                self.disturbance_active = True
                self.disturbance_magnitude = np.random.uniform(-0.15, 0.20)
                self.time_since_disturbance = 0.0
                self.system_load *= (1 + self.disturbance_magnitude)

        # Update disturbance timer
        if self.disturbance_active:
            self.time_since_disturbance += self.dt

    def _update_system_dynamics(self):
        """Update system-level frequency dynamics."""
        # Calculate total generation from agents
        self.total_generation = sum(
            agent.state.power_output for agent in self.agents.values()
        )

        # Power imbalance
        power_imbalance = self.total_generation - self.system_load

        # System inertia (sum of virtual inertias)
        total_inertia = sum(
            agent.j_virtual for agent in self.agents.values()
        )

        # System damping
        total_damping = sum(
            agent.d_damping for agent in self.agents.values()
        )

        # Swing equation for system frequency
        # J_sys * df/dt = P_gen - P_load - D_sys * delta_f
        delta_f = self.system_frequency - self.f_nom

        # RoCoF calculation
        self.system_rocof = (power_imbalance / 100.0 - total_damping * delta_f / self.f_nom) / total_inertia

        # Update frequency
        self.system_frequency += self.system_rocof * self.dt

        # Clamp frequency to realistic bounds
        self.system_frequency = np.clip(self.system_frequency, 47.0, 53.0)

    def _compute_rewards(self) -> Dict[str, float]:
        """
        Compute IEEE 2800-2022-aligned reward function (Eq. 14 in paper).

        r(t) = -|delta_f| - (df/dt)^2 - P_os - C_cost - C_comm + T_FFR + C_FFR

        Components:
        1. Frequency deviation penalty |delta_f|
        2. RoCoF penalty (df/dt)^2
        3. Power overshoot penalty P_os
        4. Power cost penalty C_cost
        5. Communication constraint penalty C_comm
        6. FFR response time bonus T_FFR
        7. FFR contribution bonus C_FFR
        """
        # Scaling weights (Eq. 15-21 in paper)
        kappa_freq = 10.0     # Frequency deviation weight
        kappa_rocof = 5.0     # RoCoF weight
        kappa_os = 2.0        # Overshoot weight
        kappa_cost = 1.0      # Power cost weight
        zeta_comm = 0.5       # Communication delay weight
        kappa_ffr_time = 2.0  # FFR response time weight
        kappa_ffr_cap = 1.5   # FFR contribution weight

        # Frequency deviation thresholds
        kappa_f_min = 0.01    # Small penalty threshold (Hz)
        kappa_f_max = 0.5     # Large penalty threshold (Hz)

        # Communication constraint
        alpha_max = 0.1       # Max communication latency (100 ms)

        # 1. Frequency deviation penalty (Eq. 15)
        delta_f = abs(self.system_frequency - self.f_nom)
        if kappa_f_min <= delta_f <= kappa_f_max:
            r_freq = -kappa_freq * delta_f
        else:
            r_freq = 0.0

        # 2. RoCoF penalty (Eq. 16) - squared for emphasis on large RoCoF
        r_rocof = -kappa_rocof * self.system_rocof ** 2

        # 3. Power overshoot penalty (Eq. 17)
        r_overshoot = 0.0
        for agent in self.agents.values():
            p_excess = max(0, agent.state.power_output - agent.params.p_max)
            if p_excess > 0:
                r_overshoot -= kappa_os * (p_excess / agent.params.p_rated) ** 2

        # 4. Power cost penalty (Eq. 18) - deviation from optimal dispatch
        r_cost = 0.0
        for agent in self.agents.values():
            p_dev = abs(agent.state.power_output - agent.state.power_scheduled)
            r_cost -= kappa_cost * (p_dev / agent.params.p_rated)

        # 5. Communication constraint penalty (Eq. 19)
        # Simulated communication latency per agent
        comm_latency = self.config.get('comm_latency', 0.05)  # 50ms default
        r_comm = -zeta_comm * max(0, comm_latency - alpha_max)

        # 6. FFR response time bonus (Eq. 20)
        r_ffr_time = 0.0
        if self.disturbance_active and self.time_since_disturbance > 0:
            dt_max = self.config.get('ffr_dt_max', 1.0)  # Max response window (s)
            total_injection = sum(
                agent.state.power_output / agent.params.p_rated
                for agent in self.agents.values()
            )
            time_factor = max(0, 1.0 - self.time_since_disturbance / dt_max)
            r_ffr_time = kappa_ffr_time * total_injection * time_factor

        # 7. FFR contribution bonus (Eq. 21)
        r_ffr_cap = 0.0
        for agent in self.agents.values():
            if agent.state.power_scheduled > 0:
                ratio = agent.state.power_output / agent.state.power_scheduled
                r_ffr_cap += kappa_ffr_cap * min(ratio, 1.0)

        # Total reward (Eq. 14)
        total_reward = (r_freq + r_rocof + r_overshoot + r_cost +
                        r_comm + r_ffr_time + r_ffr_cap)

        # All agents receive the same reward (cooperative CTDE)
        rewards = {agent_id: total_reward for agent_id in self.agent_ids}

        return rewards

    def _get_observations(self) -> Dict[str, np.ndarray]:
        """Get observations for each agent."""
        observations = {}

        for agent_id, agent in self.agents.items():
            # Agent-specific observations
            agent_obs = agent.get_observation()

            # System-level observations (shared)
            system_obs = np.array([
                (self.system_frequency - self.f_nom) / 0.5,
                self.system_rocof / 1.0,
                1.0 if self.disturbance_active else 0.0,
                self.time_since_disturbance / 10.0,
            ], dtype=np.float32)

            # Concatenate
            observations[agent_id] = np.concatenate([agent_obs, system_obs])

        return observations

    def _get_info(self) -> Dict:
        """Get additional information."""
        return {
            'metrics': self.metrics.copy(),
            'system_frequency': self.system_frequency,
            'system_rocof': self.system_rocof,
            'disturbance_active': self.disturbance_active,
            'current_step': self.current_step,
            'agent_states': {
                agent_id: agent.get_state_dict()
                for agent_id, agent in self.agents.items()
            }
        }

    def _update_metrics(self):
        """Update tracking metrics (aligned with paper evaluation metrics)."""
        # Frequency nadir
        if self.system_frequency < self.metrics['frequency_nadir']:
            self.metrics['frequency_nadir'] = self.system_frequency

        # IEEE 2800-2022 success criterion
        if self.metrics['frequency_nadir'] < self.f_nadir_threshold:
            self.metrics['success'] = False

        # Maximum RoCoF
        if abs(self.system_rocof) > self.metrics['rocof_max']:
            self.metrics['rocof_max'] = abs(self.system_rocof)

        # Running average frequency deviation
        delta_f = abs(self.system_frequency - self.f_nom)
        self.metrics['frequency_deviation'] = (
            self.metrics['frequency_deviation'] * (self.current_step - 1) + delta_f
        ) / self.current_step

        # Power overshoot
        for agent in self.agents.values():
            overshoot = max(0, agent.state.power_output - agent.params.p_max)
            pct = overshoot / agent.params.p_rated * 100
            if pct > self.metrics['power_overshoot']:
                self.metrics['power_overshoot'] = pct

        # FFR energy (cumulative)
        for agent in self.agents.values():
            ffr_power = agent.compute_ffr(self.system_frequency)
            self.metrics['ffr_energy'] += ffr_power * self.dt  # MW*s

        # FFR response time and settling time
        if self.disturbance_active:
            freq_tolerance = 0.05
            if abs(self.system_frequency - self.f_nom) < freq_tolerance:
                if self.metrics['settling_time'] == 0.0:
                    self.metrics['settling_time'] = self.time_since_disturbance
                if self.metrics['ffr_response_time'] == 0.0:
                    self.metrics['ffr_response_time'] = self.time_since_disturbance

        # Power cost
        for agent in self.agents.values():
            p_dev = abs(agent.state.power_output - agent.state.power_scheduled)
            self.metrics['power_cost'] += p_dev * self.dt

    def render(self):
        """Render the environment."""
        if self.render_mode == "human":
            print(f"Step: {self.current_step}")
            print(f"System Frequency: {self.system_frequency:.3f} Hz")
            print(f"System RoCoF: {self.system_rocof:.4f} Hz/s")
            print(f"Disturbance Active: {self.disturbance_active}")
            for agent_id, agent in self.agents.items():
                print(f"  {agent_id}: P_out={agent.state.power_output:.2f} MW")

    def close(self):
        """Clean up resources."""
        pass


def make_env(config: Optional[Dict] = None) -> HybridPowerPlantEnv:
    """Factory function to create environment."""
    return HybridPowerPlantEnv(config)
