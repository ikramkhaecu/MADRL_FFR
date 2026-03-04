# FFR-MARL: Multi-Agent Deep Reinforcement Learning for Fast Frequency Response

This repository contains the implementation of a cooperative MADRL framework that enables distributed grid-forming inverter (GFMI) agents to provide FFR services in utility-scale hybrid power plants (HPP) with 80% IBR penetration. The framework employs centralised training with decentralised execution (CTDE) and evaluates four algorithms with GRU and LSTM recurrent architectures.

### Algorithms

| Algorithm | Description |
|-----------|-------------|
| **FreqMAPPO** | Frequency-aware MAPPO with event-triggered reward shaping (proposed) |
| **MAPPO** | Multi-Agent PPO with centralised critic |
| **IPPO** | Independent PPO with decentralised learning |
| **MAA2C** | Multi-Agent Advantage Actor-Critic |

### Key Results (IEEE 118-bus, 80% IBR penetration)

| Algorithm | Success Rate | Frequency Nadir | RoCoF | Response Time |
|-----------|-------------|-----------------|-------|---------------|
| FreqMAPPO-LSTM | **96.88%** | **49.962 Hz** | **-0.317 Hz/s** | **0.211 s** |
| MAPPO-LSTM | 88.75% | 49.942 Hz | -0.806 Hz/s | 0.289 s |
| IPPO-LSTM | 80.25% | 49.878 Hz | -0.924 Hz/s | 0.374 s |
| MAA2C-LSTM | 65.10% | 49.823 Hz | -0.909 Hz/s | 0.486 s |

## Project Structure

```
ffr_marl/                     # Core research package
  ffr_marl/
    agents/                   # MADRL algorithms
      mappo.py                # Multi-Agent PPO (CTDE)
      ippo.py                 # Independent PPO
      maa2c.py                # Multi-Agent A2C
      freq_mappo.py           # FreqMAPPO (proposed)
    envs/                     # Simulation environments
      hybrid_hpp_env.py       # Hybrid power plant environment
      gfmi_dynamics.py        # Grid-forming inverter dynamics
    models/                   # Neural network architectures
      networks.py             # MLP, GRU, LSTM actor-critic networks
    rewards/                  # Reward shaping
      spectral_reward.py      # Spectral analysis-based rewards
    utils/                    # Logging & plotting
  configs/
    default.yaml              # Training configuration (Table 2)
  scripts/
    train.py                  # Main training script

Second_Manuscript_7_August_2025/  # Manuscript source
  revised_manuscript.tex          # Revised LaTeX manuscript
  Response_to_Reviewers.md        # Response letter to editor
  cas-refs.bib                    # Bibliography
  *.png / *.PNG                   # Figures
```

## Installation

```bash
# Clone repository
git clone https://github.com/ikram-ecu/ffr-marl.git
cd ffr-marl

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Install ffr_marl package
pip install -e ffr_marl/
```

## Quick Start

### Train all algorithms

```bash
python ffr_marl/scripts/train.py --config ffr_marl/configs/default.yaml
```

### Train a specific algorithm

```bash
python ffr_marl/scripts/train.py --algo freqmappo --steps 1000000 --seed 0
```

### Train with GRU/LSTM architecture

```bash
python ffr_marl/scripts/train.py --algo freqmappo --config ffr_marl/configs/default.yaml
```

## Configuration

Training hyperparameters are defined in `ffr_marl/configs/default.yaml` and match Table 2 of the manuscript:

| Parameter | Value |
|-----------|-------|
| Learning rate | 0.0005 |
| Discount factor | 0.995 |
| GAE lambda | 0.99 |
| Clipping value | 0.3 |
| Entropy coefficient | 0.01 |
| Batch size | 16 episodes |
| Hidden layers | 128-256 |
| Training steps | 10^6 |
| Seeds | {0, 1, 2, 3, 4} (N=5) |
| Success threshold | f_nadir >= 49.85 Hz |

## Environment

The `HybridPowerPlantEnv` simulates a modified IEEE 118-bus network with:
- 80% IBR penetration across 16 GFMI bus locations
- PV, Wind, and ESS agents with droop and VSG control
- Configurable load disturbances and generation loss events
- IEEE 2800-2022-aligned evaluation metrics

### State Space
System frequency, agent frequencies, RoCoF, frequency deviation, power outputs, available capacity, SoC, scheduled power, and disturbance indicators.

### Action Space
Adaptive droop gains, RoCoF gains, FFR gains, power setpoints, virtual inertia, and damping coefficients.

### Reward Function (Eq. 14)
IEEE 2800-2022-aligned reward incorporating frequency deviation, RoCoF penalty, power overshoot, economic dispatch cost, communication constraints, FFR response time, and FFR contribution.

## Reproducibility

All results are reported as mean +/- std over N=5 seeds. The following artefacts are provided:
- Training configuration (YAML)
- Environment parameters (Table 1 in paper)
- Algorithm pseudocode (Algorithm 1 in paper)
- Evaluation metrics definitions (Section 3.6 in paper)

## Citation

If you use this code, please cite:

```bibtex
@article{ikram2025ffr_marl,
  title={A novel multi-agent deep reinforcement learning framework for fast frequency response in inverter-based hybrid power plants},
  author={Ikram, Muhammad and Habibi, Daryoush and Aziz, Asma},
  journal={Sustainable Energy, Grids and Networks},
  year={2025}
}
```

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgements

The first author acknowledges the ECU Higher Degree Research (ECU-HDR) scholarship from Edith Cowan University.
