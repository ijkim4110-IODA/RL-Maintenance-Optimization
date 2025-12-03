"""
Plot learning curves from TensorBoard logs
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def read_tensorboard_logs(log_dir: str):
    """
    Read TensorBoard event files and extract training metrics.

    Args:
        log_dir: Path to the log directory

    Returns:
        Dictionary containing metrics
    """
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except ImportError:
        print("Error: tensorboard package is required.")
        print("Install with: pip install tensorboard")
        sys.exit(1)

    # Find event file
    event_files = list(Path(log_dir).glob("events.out.tfevents.*"))
    if not event_files:
        print(f"Error: No event files found in {log_dir}")
        sys.exit(1)

    # Sort by modification time and get the most recent
    event_file = str(sorted(event_files, key=lambda p: p.stat().st_mtime, reverse=True)[0])
    print(f"Reading from: {event_file}")

    # Load events
    ea = event_accumulator.EventAccumulator(event_file)
    ea.Reload()

    # Get available tags
    print(f"Available scalar tags: {ea.Tags()['scalars']}")

    # Extract metrics
    metrics = {}
    for tag in ea.Tags()['scalars']:
        events = ea.Scalars(tag)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        metrics[tag] = {'steps': steps, 'values': values}

    return metrics


def plot_learning_curve(metrics: dict, save_path: str = None, save_dir: str = None):
    """
    Plot learning curves from metrics.

    Args:
        metrics: Dictionary of metrics from TensorBoard
        save_path: Path to save the combined plot (optional)
        save_dir: Directory to save individual plots (optional)
    """
    # Check if episode_count is available to use as x-axis
    episode_count_available = 'train/episode_count' in metrics

    # If save_dir provided, save each metric separately
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

        # Get episode_count for x-axis if available
        episode_steps = None
        episode_values = None
        if episode_count_available:
            episode_steps = metrics['train/episode_count']['steps']
            episode_values = metrics['train/episode_count']['values']

        for tag, data in metrics.items():
            # Skip episode_count itself when plotting
            if tag == 'train/episode_count':
                continue

            fig, ax = plt.subplots(1, 1, figsize=(10, 6))

            steps = data['steps']
            values = data['values']

            # Use episode_count as x-axis if available and dimensions match
            if episode_count_available and len(episode_values) == len(values):
                x_data = episode_values
                x_label = 'Episode'
            else:
                x_data = steps
                x_label = 'Timestep'

            # Plot raw data only (no smoothing)
            ax.plot(x_data, values, linewidth=1, label='Learning Curve')

            ax.set_xlabel(x_label, fontsize=12)
            ax.set_ylabel(tag.split('/')[-1].replace('_', ' ').title(), fontsize=12)
            ax.set_title(f'{tag}', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend()

            plt.tight_layout()

            # Save individual plot
            metric_name = tag.split('/')[-1]
            individual_path = os.path.join(save_dir, f'{metric_name}.png')
            plt.savefig(individual_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to: {individual_path}")
            plt.close()

        return

    # Otherwise, create combined plot
    # Filter out episode_count from plotting
    plot_metrics = {k: v for k, v in metrics.items() if k != 'train/episode_count'}
    n_metrics = len(plot_metrics)

    if n_metrics == 0:
        print("No metrics to plot (only episode_count found)")
        return

    fig, axes = plt.subplots(n_metrics, 1, figsize=(12, 4 * n_metrics))

    if n_metrics == 1:
        axes = [axes]

    # Get episode_count for x-axis if available
    episode_steps = None
    episode_values = None
    if episode_count_available:
        episode_steps = metrics['train/episode_count']['steps']
        episode_values = metrics['train/episode_count']['values']

    # Plot each metric
    for idx, (tag, data) in enumerate(plot_metrics.items()):
        ax = axes[idx]
        steps = data['steps']
        values = data['values']

        # Use episode_count as x-axis if available and dimensions match
        if episode_count_available and len(episode_values) == len(values):
            x_data = episode_values
            x_label = 'Episode'
        else:
            x_data = steps
            x_label = 'Timestep'

        # Plot raw data only (no smoothing)
        ax.plot(x_data, values, linewidth=1, label='Learning Curve')

        ax.set_xlabel(x_label, fontsize=12)
        ax.set_ylabel(tag.split('/')[-1].replace('_', ' ').title(), fontsize=12)
        ax.set_title(f'{tag}', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()

    # Save if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nPlot saved to: {save_path}")

    # Show plot
    plt.show()


def plot_algorithm_curves(algorithm: str, log_dir: str, project_root: Path):
    """Plot learning curves for a specific algorithm."""
    log_path = project_root / log_dir
    
    if not log_path.exists():
        print(f"Warning: Log directory not found: {log_path}")
        return
    
    print(f"\n=== {algorithm} Learning Curve Visualization ===\n")
    print(f"Log directory: {log_path}\n")
    
    # Read TensorBoard logs
    metrics = read_tensorboard_logs(str(log_path))
    
    # Generate save directory for individual plots
    save_dir = project_root / 'visualization' / algorithm.lower()
    
    # Plot learning curves (saved individually in algorithm folder)
    plot_learning_curve(metrics, save_dir=str(save_dir))


def main():
    """Main function to plot learning curves."""
    import argparse

    parser = argparse.ArgumentParser(description='Plot learning curves from TensorBoard logs')
    parser.add_argument('--algorithm', type=str, default='all',
                        choices=['all', 'qlearning', 'dqn', 'ppo'],
                        help='Algorithm to plot (default: all)')
    parser.add_argument('--log_dir', type=str, default=None,
                        help='Path to log directory (overrides algorithm selection)')
    parser.add_argument('--save', type=str, default=None,
                        help='Path to save the plot (only used with --log_dir)')
    args = parser.parse_args()

    # Get project root
    project_root = Path(__file__).parent.parent

    # If specific log_dir provided, use that
    if args.log_dir:
        log_dir = project_root / args.log_dir
        
        if not log_dir.exists():
            print(f"Error: Log directory not found: {log_dir}")
            sys.exit(1)
        
        print(f"=== Learning Curve Visualization ===\n")
        print(f"Log directory: {log_dir}\n")
        
        metrics = read_tensorboard_logs(str(log_dir))
        
        save_path = args.save
        if save_path is None:
            save_path = project_root / 'visualization' / f'{Path(args.log_dir).name}_learning_curve.png'
            save_path = str(save_path)
        
        plot_learning_curve(metrics, save_path=save_path)
    
    # Otherwise, plot based on algorithm selection
    else:
        # Helper function to find the most recent subdirectory
        def find_latest_log_dir(base_dir: Path, pattern: str = '*') -> str:
            """Find the most recent subdirectory matching pattern."""
            subdirs = [d for d in base_dir.glob(pattern) if d.is_dir()]
            if not subdirs:
                return str(base_dir)  # Return base if no subdirs
            # Sort by modification time and get the most recent
            latest = sorted(subdirs, key=lambda p: p.stat().st_mtime, reverse=True)[0]
            return str(latest)

        # Base log directories
        base_algorithms = {
            'qlearning': 'logs/qlearning_n5',
            'dqn': 'logs/dqn_n5',
            'ppo': 'logs/ppo_n5'
        }

        # Find the most recent subdirectory for DQN and PPO
        algorithms = {}
        for algo, base_path in base_algorithms.items():
            base_full_path = project_root / base_path
            if algo in ['dqn', 'ppo']:
                # For DQN/PPO, find the most recent subdirectory (DQN_1, DQN_2, etc.)
                algorithms[algo] = find_latest_log_dir(base_full_path, f'{algo.upper()}_*')
            else:
                algorithms[algo] = str(base_full_path)
        
        if args.algorithm == 'all':
            print("=== Plotting All Algorithm Learning Curves ===")
            for algo, log_dir in algorithms.items():
                plot_algorithm_curves(algo.upper(), log_dir, project_root)
        else:
            log_dir = algorithms[args.algorithm]
            plot_algorithm_curves(args.algorithm.upper(), log_dir, project_root)


if __name__ == "__main__":
    main()
