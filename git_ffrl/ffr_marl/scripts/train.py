"""
Main Training Script for FFR-MARL Framework.

Trains and evaluates MADRL algorithms for Fast Frequency Response control.
"""

import os
import sys
import argparse
import yaml
import json
import numpy as np
import torch
from datetime import datetime
from tqdm import tqdm
from typing import Dict, List, Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ffr_marl.envs import HybridPowerPlantEnv
from ffr_marl.agents import MAPPO, IPPO, MAA2C, FreqMAPPO
from ffr_marl.utils.logger import Logger
from ffr_marl.utils.plotting import plot_training_curves, plot_frequency_response, plot_metrics_comparison


def get_agent_class(algo_name: str):
    """Get agent class by name."""
    agents = {
        'mappo': MAPPO,
        'ippo': IPPO,
        'maa2c': MAA2C,
        'freqmappo': FreqMAPPO
    }
    return agents.get(algo_name.lower())


def train_agent(
    agent,
    env: HybridPowerPlantEnv,
    total_steps: int,
    log_interval: int = 1000,
    eval_interval: int = 5000,
    logger: Optional[Logger] = None
) -> Dict:
    """
    Train a single agent.

    Args:
        agent: MARL agent
        env: Training environment
        total_steps: Total training steps
        log_interval: Steps between logging
        eval_interval: Steps between evaluation
        logger: Logger instance

    Returns:
        Training results dictionary
    """
    results = {
        'episode_rewards': [],
        'actor_loss': [],
        'critic_loss': [],
        'entropy': [],
        'eval_rewards': [],
        'eval_metrics': []
    }

    obs, info = env.reset()
    episode_reward = 0
    episode_count = 0
    step = 0

    pbar = tqdm(total=total_steps, desc="Training")

    while step < total_steps:
        # Select action
        actions, log_probs, values = agent.select_action(obs)

        # Environment step
        next_obs, rewards, terminated, truncated, info = env.step(actions)

        # Store transition
        dones = {k: terminated[k] or truncated[k] for k in terminated}

        # For FreqMAPPO, store with frequency
        if hasattr(agent, 'store_transition_with_frequency'):
            agent.store_transition_with_frequency(
                obs, actions, rewards, values, log_probs, dones,
                info['system_frequency'], info['system_rocof']
            )
        else:
            agent.store_transition(obs, actions, rewards, values, log_probs, dones)

        # Track episode reward
        episode_reward += np.mean(list(rewards.values()))

        # Check episode end
        if any(terminated.values()) or any(truncated.values()):
            results['episode_rewards'].append(episode_reward)

            if logger:
                logger.log_scalar('episode_reward', episode_reward, episode_count)
                logger.log_episode(episode_count, {
                    'reward': episode_reward,
                    'steps': step,
                    **info['metrics']
                })

            obs, info = env.reset()
            episode_reward = 0
            episode_count += 1
        else:
            obs = next_obs

        # Update agent when buffer is full
        if agent.buffer.ptr == 0 and agent.buffer.full:
            update_info = agent.update()
            results['actor_loss'].append(update_info['actor_loss'])
            results['critic_loss'].append(update_info['critic_loss'])
            results['entropy'].append(update_info['entropy'])

            if logger:
                for key, value in update_info.items():
                    logger.log_scalar(key, value, step)

        # Evaluation
        if step > 0 and step % eval_interval == 0:
            eval_reward, eval_metrics = evaluate_agent(agent, env, n_episodes=5)
            results['eval_rewards'].append(eval_reward)
            results['eval_metrics'].append(eval_metrics)

            if logger:
                logger.log_scalar('eval_reward', eval_reward, step)

        step += 1
        pbar.update(1)
        pbar.set_postfix({
            'ep': episode_count,
            'reward': f"{episode_reward:.2f}"
        })

    pbar.close()

    if logger:
        logger.save()

    return results


def evaluate_agent(
    agent,
    env: HybridPowerPlantEnv,
    n_episodes: int = 10,
    render: bool = False
) -> tuple:
    """
    Evaluate agent performance.

    Args:
        agent: Trained agent
        env: Environment
        n_episodes: Number of evaluation episodes
        render: Whether to render

    Returns:
        Mean reward and metrics
    """
    total_rewards = []
    all_metrics = {
        'frequency_nadir': [],
        'rocof_max': [],
        'settling_time': [],
        'ffr_energy': []
    }

    for ep in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        done = False

        while not done:
            actions, _, _ = agent.select_action(obs, deterministic=True)
            obs, rewards, terminated, truncated, info = env.step(actions)

            episode_reward += np.mean(list(rewards.values()))
            done = any(terminated.values()) or any(truncated.values())

            if render:
                env.render()

        total_rewards.append(episode_reward)

        # Collect metrics
        for key in all_metrics:
            if key in info['metrics']:
                all_metrics[key].append(info['metrics'][key])

    mean_reward = np.mean(total_rewards)
    mean_metrics = {k: np.mean(v) if v else 0 for k, v in all_metrics.items()}

    return mean_reward, mean_metrics


def run_experiment(config: Dict) -> Dict:
    """
    Run complete experiment comparing all algorithms.

    Args:
        config: Experiment configuration

    Returns:
        Results for all algorithms
    """
    # Create results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(config.get('results_dir', 'results'), f"experiment_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)

    # Save config
    with open(os.path.join(results_dir, 'config.yaml'), 'w') as f:
        yaml.dump(config, f)

    # Create environment
    env_config = config.get('env', {})
    env = HybridPowerPlantEnv(env_config)

    # Get dimensions
    obs_dim = env.obs_dim
    action_dim = env.action_dim
    n_agents = env.n_agents
    agent_ids = env.agent_ids

    # Agent config
    agent_config = config.get('agent', {
        'hidden_dims': [256, 256],
        'lr': 3e-4,
        'gamma': 0.99,
        'gae_lambda': 0.95,
        'clip_ratio': 0.2,
        'entropy_coef': 0.01,
        'buffer_size': 2048,
        'batch_size': 64,
        'n_epochs': 10
    })

    # Training config
    total_steps = config.get('total_steps', 100000)

    # Algorithms to compare
    algorithms = config.get('algorithms', ['mappo', 'ippo', 'maa2c', 'freqmappo'])

    all_results = {}

    for algo_name in algorithms:
        print(f"\n{'='*50}")
        print(f"Training {algo_name.upper()}")
        print(f"{'='*50}")

        # Create agent
        agent_class = get_agent_class(algo_name)
        if agent_class is None:
            print(f"Unknown algorithm: {algo_name}")
            continue

        # Device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        agent = agent_class(
            obs_dim=obs_dim,
            action_dim=action_dim,
            n_agents=n_agents,
            agent_ids=agent_ids,
            config=agent_config,
            device=device
        )

        # Logger
        logger = Logger(results_dir, algo_name)

        # Train
        results = train_agent(
            agent,
            env,
            total_steps=total_steps,
            logger=logger
        )

        all_results[algo_name] = results

        # Save checkpoint
        checkpoint_path = os.path.join(results_dir, f"{algo_name}_checkpoint.pt")
        agent.save(checkpoint_path)

        # Final evaluation
        eval_reward, eval_metrics = evaluate_agent(agent, env, n_episodes=20)
        all_results[algo_name]['final_eval_reward'] = eval_reward
        all_results[algo_name]['final_eval_metrics'] = eval_metrics

        print(f"\n{algo_name.upper()} Final Evaluation:")
        print(f"  Reward: {eval_reward:.2f}")
        for metric, value in eval_metrics.items():
            print(f"  {metric}: {value:.4f}")

    # Save all results
    results_path = os.path.join(results_dir, 'all_results.json')
    # Convert numpy arrays to lists for JSON serialization
    json_results = {}
    for algo, res in all_results.items():
        json_results[algo] = {
            k: v if not isinstance(v, np.ndarray) else v.tolist()
            for k, v in res.items()
        }
    with open(results_path, 'w') as f:
        json.dump(json_results, f, indent=2, default=str)

    # Generate figures
    figures_dir = os.path.join(results_dir, 'figures')
    os.makedirs(figures_dir, exist_ok=True)

    # Training curves
    plot_training_curves(
        {algo: {'episode_reward': res['episode_rewards']} for algo, res in all_results.items()},
        metric='episode_reward',
        save_path=os.path.join(figures_dir, 'training_curves.png'),
        title='Training Reward Comparison'
    )

    # Metrics comparison
    final_metrics = {
        algo: res.get('final_eval_metrics', {})
        for algo, res in all_results.items()
        if 'final_eval_metrics' in res
    }
    if final_metrics:
        plot_metrics_comparison(
            final_metrics,
            save_path=os.path.join(figures_dir, 'metrics_comparison.png'),
            title='Performance Metrics Comparison'
        )

    print(f"\nResults saved to: {results_dir}")

    return all_results


def main():
    parser = argparse.ArgumentParser(description='Train FFR-MARL agents')
    parser.add_argument('--config', type=str, default=None, help='Config file path')
    parser.add_argument('--algo', type=str, default='all', help='Algorithm to train')
    parser.add_argument('--steps', type=int, default=100000, help='Total training steps')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()

    # Set seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load or create config
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        config = {
            'total_steps': args.steps,
            'algorithms': ['mappo', 'ippo', 'maa2c', 'freqmappo'] if args.algo == 'all' else [args.algo],
            'results_dir': 'results',
            'env': {
                'dt': 0.1,
                'episode_length': 500
            },
            'agent': {
                'hidden_dims': [256, 256],
                'lr': 3e-4,
                'gamma': 0.99,
                'buffer_size': 2048,
                'batch_size': 64,
                'n_epochs': 10
            }
        }

    # Run experiment
    results = run_experiment(config)

    print("\nExperiment completed!")


if __name__ == '__main__':
    main()
