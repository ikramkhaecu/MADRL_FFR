"""
Spectral Reward Shaping for Frequency Control.

This module implements frequency-domain reward computation using:
1. Prony analysis for oscillation mode extraction
2. FFT-based oscillation energy penalty
3. Damping ratio rewards
4. Lyapunov-based transient energy functions
"""

import numpy as np
from scipy import signal
from scipy.linalg import hankel, svd
from typing import Dict, List, Optional, Tuple
from collections import deque


class PronyAnalyzer:
    """
    Prony analysis for extracting oscillation modes from frequency signals.

    Approximates signal as sum of exponentially damped sinusoids:
    f(t) ≈ Σ A_k * exp(σ_k * t) * cos(ω_k * t + φ_k)

    This allows extraction of:
    - Oscillation frequencies ω_k
    - Damping factors σ_k
    - Damping ratios ζ_k = -σ_k / √(σ_k² + ω_k²)
    """

    def __init__(self, order: int = 10, dt: float = 0.01):
        """
        Initialize Prony analyzer.

        Args:
            order: Model order (number of modes to extract)
            dt: Sampling time step
        """
        self.order = order
        self.dt = dt

    def analyze(self, signal_data: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract oscillation modes from signal using Prony analysis.

        Args:
            signal_data: Time series data [num_samples]

        Returns:
            Dictionary containing:
                - frequencies: Oscillation frequencies [Hz]
                - damping_factors: Damping factors σ_k
                - damping_ratios: Damping ratios ζ_k
                - amplitudes: Mode amplitudes
                - phases: Mode phases
        """
        N = len(signal_data)

        if N < 2 * self.order:
            # Not enough data for analysis
            return {
                'frequencies': np.array([]),
                'damping_factors': np.array([]),
                'damping_ratios': np.array([]),
                'amplitudes': np.array([]),
                'phases': np.array([])
            }

        try:
            # Step 1: Form data matrices
            y = signal_data[self.order:]
            H = hankel(signal_data[:N - self.order], signal_data[N - self.order - 1:-1])

            # Step 2: Solve for AR coefficients using least squares
            # H * a = -y  =>  a = -pinv(H) * y
            a, _, _, _ = np.linalg.lstsq(H, -y, rcond=None)

            # Step 3: Find roots of characteristic polynomial
            # z^n + a_1*z^(n-1) + ... + a_n = 0
            coeffs = np.concatenate([[1], a])
            roots = np.roots(coeffs)

            # Filter out numerical noise (roots should be inside/on unit circle for stable modes)
            valid_mask = np.abs(roots) < 1.5
            roots = roots[valid_mask]

            if len(roots) == 0:
                return self._empty_result()

            # Step 4: Convert roots to continuous-time poles
            # z = exp(s * dt) => s = ln(z) / dt
            s = np.log(roots + 1e-10) / self.dt

            # Extract frequencies and damping
            frequencies = np.abs(np.imag(s)) / (2 * np.pi)  # Hz
            damping_factors = np.real(s)

            # Damping ratio: ζ = -σ / √(σ² + ω²)
            omega = np.imag(s)
            damping_ratios = np.where(
                np.abs(s) > 1e-10,
                -damping_factors / np.abs(s),
                0
            )

            # Step 5: Estimate amplitudes and phases
            # Build Vandermonde matrix and solve for residues
            t = np.arange(len(signal_data)) * self.dt
            V = np.exp(np.outer(t, s))
            residues, _, _, _ = np.linalg.lstsq(V, signal_data, rcond=None)

            amplitudes = np.abs(residues)
            phases = np.angle(residues)

            # Filter to electromechanical mode range (0.1 - 2 Hz)
            em_mask = (frequencies >= 0.1) & (frequencies <= 2.0)

            return {
                'frequencies': frequencies[em_mask],
                'damping_factors': damping_factors[em_mask],
                'damping_ratios': damping_ratios[em_mask],
                'amplitudes': amplitudes[em_mask],
                'phases': phases[em_mask],
                'all_frequencies': frequencies,
                'all_damping_ratios': damping_ratios
            }

        except Exception:
            return self._empty_result()

    def _empty_result(self) -> Dict[str, np.ndarray]:
        return {
            'frequencies': np.array([]),
            'damping_factors': np.array([]),
            'damping_ratios': np.array([]),
            'amplitudes': np.array([]),
            'phases': np.array([]),
            'all_frequencies': np.array([]),
            'all_damping_ratios': np.array([])
        }


class SpectralAnalyzer:
    """
    FFT-based spectral analysis of frequency signals.
    """

    def __init__(self, dt: float = 0.01, nperseg: int = 256):
        """
        Initialize spectral analyzer.

        Args:
            dt: Sampling time step
            nperseg: Segment length for Welch's method
        """
        self.dt = dt
        self.fs = 1.0 / dt
        self.nperseg = nperseg

    def compute_psd(self, signal_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute power spectral density using Welch's method.

        Args:
            signal_data: Time series data

        Returns:
            frequencies: Frequency array [Hz]
            psd: Power spectral density
        """
        if len(signal_data) < self.nperseg:
            nperseg = len(signal_data) // 2
            if nperseg < 4:
                return np.array([]), np.array([])
        else:
            nperseg = self.nperseg

        f, psd = signal.welch(signal_data, fs=self.fs, nperseg=nperseg)
        return f, psd

    def compute_oscillation_energy(
        self,
        signal_data: np.ndarray,
        f_low: float = 0.1,
        f_high: float = 2.0
    ) -> float:
        """
        Compute total oscillation energy in specified frequency band.

        Args:
            signal_data: Time series data
            f_low: Lower frequency bound [Hz]
            f_high: Upper frequency bound [Hz]

        Returns:
            Total energy in frequency band
        """
        f, psd = self.compute_psd(signal_data)

        if len(f) == 0:
            return 0.0

        # Integrate PSD over frequency band
        mask = (f >= f_low) & (f <= f_high)
        if not np.any(mask):
            return 0.0

        energy = np.trapz(psd[mask], f[mask])
        return energy

    def compute_h_infinity_norm(self, signal_data: np.ndarray) -> float:
        """
        Compute H-infinity norm (peak of frequency response).

        Args:
            signal_data: Time series data

        Returns:
            H-infinity norm (maximum PSD value)
        """
        f, psd = self.compute_psd(signal_data)

        if len(psd) == 0:
            return 0.0

        return np.max(psd)


class LyapunovEnergyFunction:
    """
    Transient energy function based on Lyapunov stability theory.

    V = (1/2) Σ M_i ω_i² + Σ_{ij} ∫ P_ij^max sin(φ) dφ

    Reward is negative rate of change: r = -(V_{t+1} - V_t)
    """

    def __init__(self, n_buses: int, M: np.ndarray, P_max: np.ndarray):
        """
        Initialize Lyapunov energy function.

        Args:
            n_buses: Number of buses
            M: Inertia constants [n_buses]
            P_max: Maximum power transfer [n_buses, n_buses]
        """
        self.n_buses = n_buses
        self.M = M
        self.P_max = P_max

    def compute_energy(
        self,
        omega: np.ndarray,
        theta: np.ndarray,
        theta_eq: np.ndarray
    ) -> float:
        """
        Compute transient energy at current state.

        Args:
            omega: Angular frequency deviations [n_buses]
            theta: Voltage angles [n_buses]
            theta_eq: Equilibrium angles [n_buses]

        Returns:
            Total transient energy
        """
        # Kinetic energy: (1/2) Σ M_i ω_i²
        KE = 0.5 * np.sum(self.M * omega ** 2)

        # Potential energy: Σ_{ij} P_max_ij * (cos(θ_ij^eq) - cos(θ_ij))
        PE = 0.0
        for i in range(self.n_buses):
            for j in range(i + 1, self.n_buses):
                theta_ij = theta[i] - theta[j]
                theta_ij_eq = theta_eq[i] - theta_eq[j]
                PE += self.P_max[i, j] * (np.cos(theta_ij_eq) - np.cos(theta_ij))

        return KE + PE

    def compute_energy_rate(
        self,
        omega: np.ndarray,
        theta: np.ndarray,
        theta_eq: np.ndarray,
        omega_prev: np.ndarray,
        theta_prev: np.ndarray,
        dt: float = 0.01
    ) -> float:
        """
        Compute rate of change of energy (dV/dt).

        Args:
            omega: Current angular frequency deviations
            theta: Current voltage angles
            theta_eq: Equilibrium angles
            omega_prev: Previous angular frequency deviations
            theta_prev: Previous voltage angles
            dt: Time step

        Returns:
            Energy rate of change
        """
        V_curr = self.compute_energy(omega, theta, theta_eq)
        V_prev = self.compute_energy(omega_prev, theta_prev, theta_eq)

        return (V_curr - V_prev) / dt


class SpectralReward:
    """
    Complete spectral reward function combining all components.

    Total reward = w1*r_damp + w2*r_osc + w3*r_hinf + w4*r_lyap + w5*r_base
    """

    def __init__(
        self,
        buffer_size: int = 200,
        dt: float = 0.01,
        f_nom: float = 50.0,
        weights: Optional[Dict[str, float]] = None,
        prony_order: int = 10
    ):
        """
        Initialize spectral reward function.

        Args:
            buffer_size: Size of frequency buffer for spectral analysis
            dt: Sampling time step
            f_nom: Nominal frequency [Hz]
            weights: Dictionary of reward component weights
            prony_order: Order for Prony analysis
        """
        self.buffer_size = buffer_size
        self.dt = dt
        self.f_nom = f_nom

        # Default weights
        self.weights = weights or {
            'damping': 5.0,
            'oscillation': -10.0,
            'h_infinity': -2.0,
            'lyapunov': 1.0,
            'base': 1.0
        }

        # Analysis components
        self.prony = PronyAnalyzer(order=prony_order, dt=dt)
        self.spectral = SpectralAnalyzer(dt=dt)

        # Frequency buffer
        self.freq_buffer = deque(maxlen=buffer_size)
        self.rocof_buffer = deque(maxlen=buffer_size)

        # State tracking
        self.prev_omega = None
        self.prev_theta = None

        # Minimum damping threshold
        self.zeta_min = 0.03  # 3% damping

        # Lyapunov function (initialized when first used)
        self.lyapunov = None

    def reset(self):
        """Reset buffers and state."""
        self.freq_buffer.clear()
        self.rocof_buffer.clear()
        self.prev_omega = None
        self.prev_theta = None

    def initialize_lyapunov(
        self,
        n_buses: int,
        M: np.ndarray,
        P_max: np.ndarray
    ):
        """Initialize Lyapunov energy function with system parameters."""
        self.lyapunov = LyapunovEnergyFunction(n_buses, M, P_max)

    def update_buffers(self, frequency: float, rocof: float):
        """Update frequency and RoCoF buffers."""
        self.freq_buffer.append(frequency)
        self.rocof_buffer.append(rocof)

    def compute_damping_reward(self) -> Tuple[float, Dict]:
        """
        Compute reward based on oscillation mode damping.

        Returns:
            Reward value and info dictionary
        """
        if len(self.freq_buffer) < 50:  # Need enough data
            return 0.0, {}

        freq_data = np.array(self.freq_buffer) - self.f_nom  # Deviation from nominal
        prony_result = self.prony.analyze(freq_data)

        if len(prony_result['damping_ratios']) == 0:
            return 0.0, {'damping_ratios': [], 'frequencies': []}

        # Reward for minimum damping above threshold
        min_damping = np.min(prony_result['damping_ratios'])
        reward = self.weights['damping'] * (min_damping - self.zeta_min)

        # Penalize poorly damped modes more heavily
        poorly_damped = prony_result['damping_ratios'] < self.zeta_min
        if np.any(poorly_damped):
            reward -= 2.0 * np.sum(self.zeta_min - prony_result['damping_ratios'][poorly_damped])

        return reward, {
            'damping_ratios': prony_result['damping_ratios'].tolist(),
            'frequencies': prony_result['frequencies'].tolist(),
            'min_damping': min_damping
        }

    def compute_oscillation_reward(self) -> Tuple[float, Dict]:
        """
        Compute penalty for oscillation energy in critical frequency band.

        Returns:
            Reward value and info dictionary
        """
        if len(self.freq_buffer) < 50:
            return 0.0, {}

        freq_data = np.array(self.freq_buffer) - self.f_nom

        # Compute energy in inter-area mode band (0.1-1 Hz) and local mode band (1-2 Hz)
        energy_interarea = self.spectral.compute_oscillation_energy(freq_data, 0.1, 1.0)
        energy_local = self.spectral.compute_oscillation_energy(freq_data, 1.0, 2.0)
        total_energy = energy_interarea + energy_local

        reward = self.weights['oscillation'] * total_energy

        return reward, {
            'oscillation_energy': total_energy,
            'interarea_energy': energy_interarea,
            'local_energy': energy_local
        }

    def compute_h_infinity_reward(self) -> Tuple[float, Dict]:
        """
        Compute penalty based on H-infinity norm (peak frequency response).

        Returns:
            Reward value and info dictionary
        """
        if len(self.freq_buffer) < 50:
            return 0.0, {}

        freq_data = np.array(self.freq_buffer) - self.f_nom
        h_inf = self.spectral.compute_h_infinity_norm(freq_data)

        reward = self.weights['h_infinity'] * h_inf

        return reward, {'h_infinity_norm': h_inf}

    def compute_lyapunov_reward(
        self,
        omega: np.ndarray,
        theta: np.ndarray,
        theta_eq: np.ndarray
    ) -> Tuple[float, Dict]:
        """
        Compute reward based on Lyapunov energy decrease.

        Args:
            omega: Current angular frequency deviations
            theta: Current voltage angles
            theta_eq: Equilibrium angles

        Returns:
            Reward value and info dictionary
        """
        if self.lyapunov is None:
            return 0.0, {}

        if self.prev_omega is None:
            self.prev_omega = omega.copy()
            self.prev_theta = theta.copy()
            return 0.0, {}

        # Compute energy rate
        dV_dt = self.lyapunov.compute_energy_rate(
            omega, theta, theta_eq,
            self.prev_omega, self.prev_theta,
            self.dt
        )

        # Reward energy decrease (negative dV/dt is good)
        reward = self.weights['lyapunov'] * (-dV_dt)

        # Update previous state
        self.prev_omega = omega.copy()
        self.prev_theta = theta.copy()

        V_curr = self.lyapunov.compute_energy(omega, theta, theta_eq)

        return reward, {
            'energy_rate': dV_dt,
            'total_energy': V_curr
        }

    def compute_base_reward(
        self,
        frequency: float,
        rocof: float,
        power_error: float = 0.0
    ) -> Tuple[float, Dict]:
        """
        Compute base time-domain reward components.

        Args:
            frequency: Current system frequency
            rocof: Current rate of change of frequency
            power_error: Power tracking error

        Returns:
            Reward value and info dictionary
        """
        # Frequency deviation penalty
        delta_f = frequency - self.f_nom
        r_freq = -np.abs(delta_f) ** 2

        # RoCoF penalty
        r_rocof = -np.abs(rocof) ** 2

        # Power error penalty
        r_power = -np.abs(power_error) ** 2

        reward = self.weights['base'] * (r_freq + 0.5 * r_rocof + 0.1 * r_power)

        return reward, {
            'frequency_deviation': delta_f,
            'rocof': rocof,
            'power_error': power_error
        }

    def compute_total_reward(
        self,
        frequency: float,
        rocof: float,
        omega: Optional[np.ndarray] = None,
        theta: Optional[np.ndarray] = None,
        theta_eq: Optional[np.ndarray] = None,
        power_error: float = 0.0
    ) -> Tuple[float, Dict]:
        """
        Compute total spectral reward.

        Args:
            frequency: Current system frequency
            rocof: Current rate of change of frequency
            omega: Angular frequency deviations (for Lyapunov)
            theta: Voltage angles (for Lyapunov)
            theta_eq: Equilibrium angles (for Lyapunov)
            power_error: Power tracking error

        Returns:
            Total reward and detailed info dictionary
        """
        # Update buffers
        self.update_buffers(frequency, rocof)

        # Compute all components
        r_damp, info_damp = self.compute_damping_reward()
        r_osc, info_osc = self.compute_oscillation_reward()
        r_hinf, info_hinf = self.compute_h_infinity_reward()
        r_base, info_base = self.compute_base_reward(frequency, rocof, power_error)

        # Lyapunov reward if state available
        if omega is not None and theta is not None and theta_eq is not None:
            r_lyap, info_lyap = self.compute_lyapunov_reward(omega, theta, theta_eq)
        else:
            r_lyap, info_lyap = 0.0, {}

        # Total reward
        total_reward = r_damp + r_osc + r_hinf + r_lyap + r_base

        # Combine info
        info = {
            'total_reward': total_reward,
            'reward_components': {
                'damping': r_damp,
                'oscillation': r_osc,
                'h_infinity': r_hinf,
                'lyapunov': r_lyap,
                'base': r_base
            },
            'damping_info': info_damp,
            'oscillation_info': info_osc,
            'h_infinity_info': info_hinf,
            'lyapunov_info': info_lyap,
            'base_info': info_base
        }

        return total_reward, info


class ConstraintCost:
    """
    Compute constraint violation costs for constrained MDP.
    """

    def __init__(
        self,
        f_min: float = 49.5,
        f_max: float = 50.5,
        rocof_max: float = 1.0,
        p_max: Optional[np.ndarray] = None,
        ramp_max: Optional[np.ndarray] = None
    ):
        """
        Initialize constraint cost function.

        Args:
            f_min: Minimum allowed frequency [Hz]
            f_max: Maximum allowed frequency [Hz]
            rocof_max: Maximum allowed RoCoF [Hz/s]
            p_max: Maximum power for each agent [n_agents]
            ramp_max: Maximum ramp rate for each agent [n_agents]
        """
        self.f_min = f_min
        self.f_max = f_max
        self.rocof_max = rocof_max
        self.p_max = p_max
        self.ramp_max = ramp_max

    def compute(
        self,
        frequency: float,
        rocof: float,
        power: Optional[np.ndarray] = None,
        power_prev: Optional[np.ndarray] = None,
        dt: float = 0.01
    ) -> Dict[str, float]:
        """
        Compute constraint costs.

        Args:
            frequency: Current frequency
            rocof: Current RoCoF
            power: Current agent powers
            power_prev: Previous agent powers
            dt: Time step

        Returns:
            Dictionary of constraint costs (1 if violated, 0 otherwise)
        """
        costs = {}

        # Under-frequency constraint
        costs['under_frequency'] = 1.0 if frequency < self.f_min else 0.0

        # Over-frequency constraint
        costs['over_frequency'] = 1.0 if frequency > self.f_max else 0.0

        # RoCoF constraint
        costs['rocof'] = 1.0 if np.abs(rocof) > self.rocof_max else 0.0

        # Capacity constraints
        if power is not None and self.p_max is not None:
            capacity_violations = np.sum(np.abs(power) > self.p_max)
            costs['capacity'] = float(capacity_violations > 0)
        else:
            costs['capacity'] = 0.0

        # Ramp rate constraints
        if power is not None and power_prev is not None and self.ramp_max is not None:
            ramp = np.abs(power - power_prev) / dt
            ramp_violations = np.sum(ramp > self.ramp_max)
            costs['ramp'] = float(ramp_violations > 0)
        else:
            costs['ramp'] = 0.0

        # Total cost
        costs['total'] = sum(costs.values())

        return costs
