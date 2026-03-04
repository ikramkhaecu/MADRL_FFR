"""Plotting utilities for results visualization."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional
import os


def set_style():
    """Set publication-quality plot style."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 14,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 11,
        'figure.figsize': (8, 6),
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight'
    })


def plot_training_curves(
    results: Dict[str, Dict],
    metric: str = 'episode_reward',
    save_path: Optional[str] = None,
    title: str = 'Training Comparison',
    smooth_window: int = 10
):
    """
    Plot training curves for multiple algorithms.

    Args:
        results: Dict mapping algorithm name to training data
        metric: Metric to plot
        save_path: Path to save figure
        title: Plot title
        smooth_window: Window for smoothing
    """
    set_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = sns.color_palette("husl", len(results))

    for i, (algo_name, data) in enumerate(results.items()):
        if metric in data:
            values = np.array(data[metric])
            steps = np.arange(len(values))

            # Smooth
            if smooth_window > 1 and len(values) > smooth_window:
                kernel = np.ones(smooth_window) / smooth_window
                smoothed = np.convolve(values, kernel, mode='valid')
                steps_smooth = steps[smooth_window-1:]
            else:
                smoothed = values
                steps_smooth = steps

            ax.plot(steps_smooth, smoothed, label=algo_name, color=colors[i], linewidth=2)

            # Add confidence interval (using rolling std)
            if len(values) > smooth_window:
                rolling_std = np.array([
                    np.std(values[max(0, j-smooth_window):j+1])
                    for j in range(len(smoothed))
                ])
                ax.fill_between(
                    steps_smooth,
                    smoothed - rolling_std,
                    smoothed + rolling_std,
                    alpha=0.2,
                    color=colors[i]
                )

    ax.set_xlabel('Training Steps')
    ax.set_ylabel(metric.replace('_', ' ').title())
    ax.set_title(title)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path)
        print(f"Saved training curves to {save_path}")

    plt.close()
    return fig


def plot_frequency_response(
    time: np.ndarray,
    frequencies: Dict[str, np.ndarray],
    save_path: Optional[str] = None,
    title: str = 'Frequency Response Comparison',
    f_nom: float = 50.0
):
    """
    Plot frequency response for multiple algorithms.

    Args:
        time: Time array
        frequencies: Dict mapping algo name to frequency trajectory
        save_path: Path to save figure
        title: Plot title
        f_nom: Nominal frequency
    """
    set_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = sns.color_palette("husl", len(frequencies))

    for i, (algo_name, freq) in enumerate(frequencies.items()):
        ax.plot(time, freq, label=algo_name, color=colors[i], linewidth=2)

    # Add nominal frequency line
    ax.axhline(y=f_nom, color='black', linestyle='--', linewidth=1, label='Nominal (50 Hz)')

    # Add frequency bounds
    ax.axhline(y=49.5, color='red', linestyle=':', linewidth=1, alpha=0.5)
    ax.axhline(y=50.5, color='red', linestyle=':', linewidth=1, alpha=0.5)
    ax.fill_between(time, 49.5, 50.5, alpha=0.1, color='green', label='Normal Band')

    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Frequency (Hz)')
    ax.set_title(title)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_ylim([49.0, 51.0])

    if save_path:
        plt.savefig(save_path)
        print(f"Saved frequency response to {save_path}")

    plt.close()
    return fig


def plot_power_dispatch(
    time: np.ndarray,
    powers: Dict[str, Dict[str, np.ndarray]],
    save_path: Optional[str] = None,
    title: str = 'Power Dispatch Comparison'
):
    """
    Plot power dispatch for each agent across algorithms.

    Args:
        time: Time array
        powers: Dict[algo_name][agent_id] -> power trajectory
        save_path: Path to save figure
    """
    set_style()

    agent_ids = list(list(powers.values())[0].keys())
    n_agents = len(agent_ids)

    fig, axes = plt.subplots(n_agents, 1, figsize=(10, 4*n_agents), sharex=True)
    if n_agents == 1:
        axes = [axes]

    colors = sns.color_palette("husl", len(powers))

    for ax, agent_id in zip(axes, agent_ids):
        for i, (algo_name, agent_powers) in enumerate(powers.items()):
            ax.plot(time, agent_powers[agent_id], label=algo_name, color=colors[i], linewidth=2)

        ax.set_ylabel(f'{agent_id.upper()} Power (MW)')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Time (s)')
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
        print(f"Saved power dispatch to {save_path}")

    plt.close()
    return fig


def plot_metrics_comparison(
    metrics: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
    title: str = 'Performance Metrics Comparison'
):
    """
    Plot bar chart comparing metrics across algorithms.

    Args:
        metrics: Dict[algo_name][metric_name] -> value
    """
    set_style()

    algo_names = list(metrics.keys())
    metric_names = list(list(metrics.values())[0].keys())

    n_metrics = len(metric_names)
    n_algos = len(algo_names)

    fig, axes = plt.subplots(1, n_metrics, figsize=(4*n_metrics, 5))
    if n_metrics == 1:
        axes = [axes]

    colors = sns.color_palette("husl", n_algos)

    for ax, metric_name in zip(axes, metric_names):
        values = [metrics[algo][metric_name] for algo in algo_names]
        bars = ax.bar(algo_names, values, color=colors)

        ax.set_ylabel(metric_name.replace('_', ' ').title())
        ax.set_title(metric_name.replace('_', ' ').title())

        # Rotate x labels
        ax.set_xticklabels(algo_names, rotation=45, ha='right')

        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width()/2,
                bar.get_height(),
                f'{val:.3f}',
                ha='center',
                va='bottom',
                fontsize=10
            )

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
        print(f"Saved metrics comparison to {save_path}")

    plt.close()
    return fig


def create_all_figures(results_dir: str, output_dir: str):
    """Generate all figures from results directory."""
    os.makedirs(output_dir, exist_ok=True)

    # This function would load results and create all figures
    # Implementation depends on how results are saved
    print(f"Generating figures in {output_dir}")
