"""Logging utilities for training."""

import os
import json
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional
from collections import defaultdict


class Logger:
    """Simple logger for training metrics."""

    def __init__(self, log_dir: str, experiment_name: str = "experiment"):
        self.log_dir = log_dir
        self.experiment_name = experiment_name

        # Create log directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(log_dir, f"{experiment_name}_{timestamp}")
        os.makedirs(self.run_dir, exist_ok=True)

        # Metrics storage
        self.metrics = defaultdict(list)
        self.episode_data = []

    def log_scalar(self, name: str, value: float, step: int):
        """Log a scalar value."""
        self.metrics[name].append({'step': step, 'value': value})

    def log_episode(self, episode: int, metrics: Dict[str, float]):
        """Log episode metrics."""
        metrics['episode'] = episode
        self.episode_data.append(metrics)

    def save(self):
        """Save all logged data to files."""
        # Save metrics
        metrics_path = os.path.join(self.run_dir, 'metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(dict(self.metrics), f, indent=2)

        # Save episode data
        episode_path = os.path.join(self.run_dir, 'episodes.json')
        with open(episode_path, 'w') as f:
            json.dump(self.episode_data, f, indent=2)

    def get_metrics(self) -> Dict[str, list]:
        """Get all logged metrics."""
        return dict(self.metrics)
