"""
Grid-Forming Inverter (GFMI) Dynamics Module

Implements:
- Virtual Synchronous Generator (VSG) control with swing equation
- Droop control for frequency regulation
- Fast Frequency Response (FFR) contribution calculation
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
from collections import deque


@dataclass
class GFMIParameters:
    """Parameters for a Grid-Forming Inverter agent."""

    # Droop control parameters
    k_droop: float = 0.04          # Droop gain (p.u./Hz)
    k_droop_min: float = 0.01      # Minimum droop gain
    k_droop_max: float = 0.10      # Maximum droop gain

    # RoCoF control parameters
    k_rocof: float = 0.5           # RoCoF gain (p.u./(Hz/s))
    k_rocof_min: float = 0.1
    k_rocof_max: float = 2.0

    # VSG parameters
    j_virtual: float = 5.0         # Virtual inertia constant (s)
    j_min: float = 2.0
    j_max: float = 10.0
    d_damping: float = 20.0        # Damping coefficient (p.u./Hz)
    d_min: float = 5.0
    d_max: float = 50.0

    # FFR parameters
    k_ffr: float = 0.5             # FFR gain (p.u./Hz)
    f_uf: float = 49.8             # Under-frequency threshold (Hz)
    f_of: float = 50.2             # Over-frequency threshold (Hz)

    # Power limits
    p_rated: float = 10.0          # Rated power (MW)
    p_min: float = 0.0             # Minimum power (MW)
    p_max: float = 10.0            # Maximum power (MW)

    # For ESS agents
    soc_min: float = 0.1           # Minimum state of charge
    soc_max: float = 0.9           # Maximum state of charge
    efficiency: float = 0.95       # Round-trip efficiency


@dataclass
class GFMIState:
    """State of a GFMI agent."""
    frequency: float = 50.0        # Local frequency (Hz)
    power_output: float = 0.0      # Current output power (MW)
    power_available: float = 10.0  # Available capacity (MW)
    power_scheduled: float = 5.0   # Scheduled power (MW)
    soc: float = 0.5               # State of charge (for ESS)
    rocof: float = 0.0             # Rate of change of frequency (Hz/s)


class DroopController:
    """
    Droop control implementation for GFMI.

    P_ref = P_sch - K_droop * delta_f - K_rocof * (df/dt)
    """

    def __init__(self, params: GFMIParameters):
        self.params = params
        self.f_nom = 50.0  # Nominal frequency (Hz)

    def compute_power_reference(
        self,
        p_scheduled: float,
        frequency: float,
        rocof: float,
        k_droop: Optional[float] = None,
        k_rocof: Optional[float] = None
    ) -> float:
        """
        Compute power reference using droop control.

        Args:
            p_scheduled: Scheduled power setpoint (MW)
            frequency: Current system frequency (Hz)
            rocof: Rate of change of frequency (Hz/s)
            k_droop: Optional override for droop gain
            k_rocof: Optional override for RoCoF gain

        Returns:
            Power reference (MW)
        """
        k_d = k_droop if k_droop is not None else self.params.k_droop
        k_r = k_rocof if k_rocof is not None else self.params.k_rocof

        delta_f = frequency - self.f_nom

        # Droop response (increase power when frequency drops)
        p_droop = -k_d * delta_f * self.params.p_rated

        # RoCoF response (provide inertial support)
        p_rocof = -k_r * rocof * self.params.p_rated

        p_ref = p_scheduled + p_droop + p_rocof

        # Clamp to power limits
        return np.clip(p_ref, self.params.p_min, self.params.p_max)


class VSGController:
    """
    Virtual Synchronous Generator (VSG) control implementation.

    Implements the swing equation:
    J * (df/dt) = P_ref - P_out - D * f
    """

    def __init__(self, params: GFMIParameters, dt: float = 0.1):
        self.params = params
        self.dt = dt  # Time step (seconds)
        self.f_nom = 50.0

        # Internal state
        self.frequency = 50.0
        self.rocof = 0.0

        # History buffers for memory-aware control
        self.freq_history = deque(maxlen=100)
        self.rocof_history = deque(maxlen=100)

    def step(
        self,
        p_ref: float,
        p_out: float,
        j_virtual: Optional[float] = None,
        d_damping: Optional[float] = None
    ) -> Tuple[float, float]:
        """
        Execute one time step of VSG dynamics.

        Swing equation: J * (df/dt) = P_ref - P_out - D * delta_f

        Args:
            p_ref: Power reference (MW)
            p_out: Actual output power (MW)
            j_virtual: Optional override for virtual inertia
            d_damping: Optional override for damping

        Returns:
            Tuple of (frequency, rocof)
        """
        j = j_virtual if j_virtual is not None else self.params.j_virtual
        d = d_damping if d_damping is not None else self.params.d_damping

        delta_f = self.frequency - self.f_nom

        # Power imbalance
        p_imbalance = p_ref - p_out

        # Swing equation: J * df/dt = P_imbalance - D * delta_f
        # Convert power to per-unit (assuming 100 MVA base)
        p_imbalance_pu = p_imbalance / 100.0

        # Rate of change of frequency
        self.rocof = (p_imbalance_pu - d * delta_f / self.f_nom) / j

        # Update frequency using Euler integration
        self.frequency += self.rocof * self.dt

        # Store history
        self.freq_history.append(self.frequency)
        self.rocof_history.append(self.rocof)

        return self.frequency, self.rocof

    def get_frequency_nadir(self) -> float:
        """Get the minimum frequency from history."""
        if len(self.freq_history) == 0:
            return self.f_nom
        return min(self.freq_history)

    def get_rocof_max(self) -> float:
        """Get the maximum absolute RoCoF from history."""
        if len(self.rocof_history) == 0:
            return 0.0
        return max(abs(r) for r in self.rocof_history)

    def reset(self):
        """Reset VSG state."""
        self.frequency = self.f_nom
        self.rocof = 0.0
        self.freq_history.clear()
        self.rocof_history.clear()


class GFMIDynamics:
    """
    Complete GFMI dynamics combining droop and VSG control.

    This class manages the full dynamics of a grid-forming inverter
    including droop control, VSG emulation, and FFR contribution.
    """

    def __init__(
        self,
        agent_id: str,
        agent_type: str,  # 'pv', 'wind', or 'ess'
        params: Optional[GFMIParameters] = None,
        dt: float = 0.1
    ):
        self.agent_id = agent_id
        self.agent_type = agent_type
        self.params = params or GFMIParameters()
        self.dt = dt

        # Controllers
        self.droop = DroopController(self.params)
        self.vsg = VSGController(self.params, dt)

        # State
        self.state = GFMIState()

        # Adaptive parameters (can be modified by RL agent)
        self.k_droop = self.params.k_droop
        self.k_rocof = self.params.k_rocof
        self.j_virtual = self.params.j_virtual
        self.d_damping = self.params.d_damping

    def set_action(self, action: Dict[str, float]):
        """
        Apply RL agent action to update control parameters.

        Args:
            action: Dictionary with keys:
                - 'k_droop': Normalized droop gain [-1, 1]
                - 'k_rocof': Normalized RoCoF gain [-1, 1]
                - 'p_setpoint': Normalized power setpoint [-1, 1]
                - 'j_virtual': Normalized virtual inertia [-1, 1]
        """
        # Scale normalized actions to actual parameter ranges
        if 'k_droop' in action:
            self.k_droop = self._scale_action(
                action['k_droop'],
                self.params.k_droop_min,
                self.params.k_droop_max
            )

        if 'k_rocof' in action:
            self.k_rocof = self._scale_action(
                action['k_rocof'],
                self.params.k_rocof_min,
                self.params.k_rocof_max
            )

        if 'j_virtual' in action:
            self.j_virtual = self._scale_action(
                action['j_virtual'],
                self.params.j_min,
                self.params.j_max
            )

        if 'p_setpoint' in action:
            self.state.power_scheduled = self._scale_action(
                action['p_setpoint'],
                self.params.p_min,
                self.params.p_max
            )

    def _scale_action(self, normalized: float, min_val: float, max_val: float) -> float:
        """Scale normalized action [-1, 1] to actual range."""
        return min_val + (normalized + 1) * 0.5 * (max_val - min_val)

    def step(self, system_frequency: float, system_rocof: float) -> Dict[str, float]:
        """
        Execute one time step of GFMI dynamics.

        Args:
            system_frequency: Current system frequency (Hz)
            system_rocof: System-wide RoCoF (Hz/s)

        Returns:
            Dictionary with updated state values
        """
        # Compute power reference from droop control
        p_ref = self.droop.compute_power_reference(
            self.state.power_scheduled,
            system_frequency,
            system_rocof,
            k_droop=self.k_droop,
            k_rocof=self.k_rocof
        )

        # Add FFR contribution if under-frequency
        p_ffr = self.compute_ffr(system_frequency)
        p_ref += p_ffr

        # Clamp to available capacity
        p_ref = min(p_ref, self.state.power_available)

        # For ESS, also check SoC constraints
        if self.agent_type == 'ess':
            p_ref = self._apply_soc_constraints(p_ref)

        # Update VSG dynamics
        local_freq, local_rocof = self.vsg.step(
            p_ref,
            self.state.power_output,
            j_virtual=self.j_virtual,
            d_damping=self.d_damping
        )

        # Update state
        self.state.frequency = local_freq
        self.state.rocof = local_rocof
        self.state.power_output = p_ref  # Assuming perfect tracking

        # Update SoC for ESS
        if self.agent_type == 'ess':
            self._update_soc(p_ref)

        return self.get_state_dict()

    def compute_ffr(self, frequency: float) -> float:
        """
        Compute Fast Frequency Response contribution.

        FFR activates when frequency drops below threshold.

        Args:
            frequency: Current system frequency (Hz)

        Returns:
            FFR power contribution (MW)
        """
        if frequency < self.params.f_uf:
            # Under-frequency: provide positive power
            delta_f = self.params.f_uf - frequency
            p_ffr = self.params.k_ffr * delta_f * self.params.p_rated
            return min(p_ffr, self.state.power_available - self.state.power_output)
        elif frequency > self.params.f_of:
            # Over-frequency: reduce power
            delta_f = frequency - self.params.f_of
            p_ffr = -self.params.k_ffr * delta_f * self.params.p_rated
            return max(p_ffr, -self.state.power_output)
        return 0.0

    def _apply_soc_constraints(self, p_ref: float) -> float:
        """Apply SoC constraints for ESS agents."""
        if self.state.soc <= self.params.soc_min and p_ref > 0:
            # Cannot discharge further
            return 0.0
        if self.state.soc >= self.params.soc_max and p_ref < 0:
            # Cannot charge further
            return 0.0
        return p_ref

    def _update_soc(self, power: float):
        """Update state of charge for ESS."""
        # Positive power = discharging, negative = charging
        energy_change = power * self.dt / 3600  # Convert to MWh
        capacity = self.params.p_rated * 4  # Assume 4-hour storage

        if power > 0:
            # Discharging
            soc_change = -energy_change / (capacity * self.params.efficiency)
        else:
            # Charging
            soc_change = -energy_change * self.params.efficiency / capacity

        self.state.soc = np.clip(
            self.state.soc + soc_change,
            self.params.soc_min,
            self.params.soc_max
        )

    def get_state_dict(self) -> Dict[str, float]:
        """Get current state as dictionary."""
        return {
            'frequency': self.state.frequency,
            'rocof': self.state.rocof,
            'power_output': self.state.power_output,
            'power_available': self.state.power_available,
            'power_scheduled': self.state.power_scheduled,
            'soc': self.state.soc if self.agent_type == 'ess' else 0.0,
            'k_droop': self.k_droop,
            'k_rocof': self.k_rocof,
            'j_virtual': self.j_virtual,
        }

    def get_observation(self) -> np.ndarray:
        """Get observation vector for RL agent."""
        return np.array([
            (self.state.frequency - 50.0) / 0.5,  # Normalized frequency deviation
            self.state.rocof / 1.0,                # Normalized RoCoF
            self.state.power_output / self.params.p_rated,
            self.state.power_available / self.params.p_rated,
            self.state.power_scheduled / self.params.p_rated,
            self.state.soc if self.agent_type == 'ess' else 0.5,
            self.k_droop / self.params.k_droop_max,
            self.k_rocof / self.params.k_rocof_max,
        ], dtype=np.float32)

    def reset(self, initial_soc: float = 0.5):
        """Reset GFMI to initial state."""
        self.state = GFMIState(soc=initial_soc)
        self.vsg.reset()
        self.k_droop = self.params.k_droop
        self.k_rocof = self.params.k_rocof
        self.j_virtual = self.params.j_virtual
        self.d_damping = self.params.d_damping
