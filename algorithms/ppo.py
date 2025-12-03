"""
PPO for Manufacturing System Maintenance using Stable-Baselines3
Professional implementation using industry-standard library
"""

import numpy as np
import time
import argparse
from typing import Dict

# Stable-Baselines3 imports
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environments.gym_wrapper import make_env
from environments.maintenance_environment import MaintenanceEnv


class TrainingCallback(BaseCallback):
    """Custom callback for tracking training progress and timing."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_returns = []
        self.current_episode_reward = 0
        self.episode_count = 0

    def _on_step(self) -> bool:
        """Called at each environment step."""
        # Accumulate reward
        self.current_episode_reward += self.locals['rewards'][0]

        # Check if episode ended
        if self.locals['dones'][0]:
            self.episode_returns.append(self.current_episode_reward)
            self.current_episode_reward = 0
            self.episode_count += 1

            # Log to tensorboard
            self.logger.record("train/episode_return", self.episode_returns[-1])
            self.logger.record("train/episode_count", self.episode_count)

            # Print progress every 1000 episodes
            if self.episode_count % 1000 == 0 and self.verbose:
                recent_mean = np.mean(self.episode_returns[-100:])
                print(f"Episode {self.episode_count}: "
                      f"Recent mean return = {recent_mean:.4f} (x 10^3)")
                self.logger.record("train/mean_return_100ep", recent_mean)

        return True


def train_ppo(
    n_components: int = 5,
    n_episodes: int = 30000,
    learning_rate: float = 0.001,
    n_steps: int = 256,  # Collect more steps before update
    batch_size: int = 256,
    n_epochs: int = 20,
    gamma: float = 1.0,
    clip_range: float = 0.2,
    verbose: bool = True,
    seed: int = 42,
    use_tensorboard: bool = True
) -> Dict:
    """
    Train PPO agent using Stable-Baselines3.

    Args:
        n_components: Number of components
        n_episodes: Number of training episodes
        learning_rate: Learning rate
        n_steps: Number of steps to collect before update
        batch_size: Batch size for updates
        n_epochs: Number of epochs per update
        gamma: Discount factor
        clip_range: PPO clipping parameter
        verbose: Print progress
        seed: Random seed

    Returns:
        results: Training results
    """
    if verbose:
        print("=== PPO Training (Stable-Baselines3) ===")
        print(f"Components: {n_components}")
        print(f"Target episodes: {n_episodes}")
        print(f"Learning rate: {learning_rate}")
        print(f"n_steps: {n_steps}")
        print(f"batch_size: {batch_size}")
        print(f"n_epochs: {n_epochs}")
        print(f"gamma: {gamma}")
        print(f"clip_range: {clip_range}")
        print()

    # Create environment
    env = make_env(n_components=n_components, mission_duration=60, flatten_action=True)
    env = DummyVecEnv([lambda: env])

    # Setup TensorBoard logging
    tensorboard_log = None
    if use_tensorboard:
        log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               'logs', f'ppo_n{n_components}')
        tensorboard_log = log_dir
        if verbose:
            print(f"TensorBoard logging enabled: {tensorboard_log}")
            print(f"Run: tensorboard --logdir logs/")
            print()

    # Create PPO model
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        clip_range=clip_range,
        verbose=0,
        seed=seed,
        device='cpu',
        tensorboard_log=tensorboard_log
    )

    if verbose:
        print(f"Model created with policy network:")
        print(f"  Policy: MlpPolicy (default: [64, 64])")
        print(f"  Total parameters: {sum(p.numel() for p in model.policy.parameters()):,}")
        print()

    # Create callback for tracking
    callback = TrainingCallback(verbose=verbose)

    # Train
    start_time = time.time()

    # Calculate total timesteps needed
    # Each episode has ~60 steps, so total_timesteps = n_episodes * 60
    total_timesteps = n_episodes * 60

    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        progress_bar=verbose
    )

    cpu_time = time.time() - start_time

    # Calculate time metrics
    total_steps = callback.episode_count * 60  # Approximate
    fps = total_steps / cpu_time if cpu_time > 0 else 0
    time_per_episode = cpu_time / callback.episode_count if callback.episode_count > 0 else 0

    if verbose:
        print(f"\n{'='*60}")
        print("TRAINING TIME METRICS")
        print(f"{'='*60}")
        print(f"Total training time:     {cpu_time:.4f} seconds ({cpu_time/60:.2f} minutes)")
        print(f"Episodes completed:      {callback.episode_count}")
        print(f"Time per episode:        {time_per_episode:.4f} seconds")
        print(f"Sampling speed (FPS):    {fps:.2f} frames/second")
        print(f"Total timesteps:         {total_steps:,}")
        print(f"{'='*60}\n")

    return {
        'model': model,
        'episode_returns': callback.episode_returns,
        'cpu_time': cpu_time,
        'episodes_completed': callback.episode_count,
        'time_per_episode': time_per_episode,
        'fps': fps,
        'total_steps': total_steps
    }


def evaluate_policy(
    model: PPO,
    n_components: int = 5,
    n_episodes: int = 100,
    seed: int = 123,
    verbose: bool = True
) -> Dict:
    """
    Evaluate trained PPO policy.

    Args:
        model: Trained PPO model
        n_components: Number of components
        n_episodes: Number of evaluation episodes
        seed: Random seed
        verbose: Print results

    Returns:
        results: Evaluation metrics
    """
    # Create fresh environment for evaluation
    eval_env = make_env(n_components=n_components, mission_duration=60, flatten_action=True)

    returns = []
    np.random.seed(seed)

    for episode in range(n_episodes):
        obs, _ = eval_env.reset(seed=seed + episode)
        episode_return = 0
        done = False

        while not done:
            # Get action from model (deterministic)
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = eval_env.step(action)
            episode_return += reward
            done = terminated or truncated

        returns.append(episode_return)

    results = {
        'mean_return': np.mean(returns),
        'std_return': np.std(returns),
        'min_return': np.min(returns),
        'max_return': np.max(returns),
        'n_episodes': n_episodes
    }

    if verbose:
        print("\n=== Policy Evaluation ===")
        print(f"Mean return: {results['mean_return']:.4f} (x 10^3 USD) = ${results['mean_return'] * 1000:,.2f}")
        print(f"Std return: {results['std_return']:.4f}")
        print(f"Min return: {results['min_return']:.4f}")
        print(f"Max return: {results['max_return']:.4f}")

    return results


def main():
    """Run PPO training and evaluation."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_components', type=int, default=5,
                        help='Number of components (default=5)')
    parser.add_argument('--n_episodes', type=int, default=30000,
                        help='Number of training episodes (default=20000)')
    parser.add_argument('--learning_rate', type=float, default=0.0003,
                        help='Learning rate (default=0.0003)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default=42)')
    args = parser.parse_args()

    print(f"=== PPO for Maintenance (N={args.n_components}) ===\n")

    # Train PPO
    train_results = train_ppo(
        n_components=args.n_components,
        n_episodes=args.n_episodes,
        learning_rate=args.learning_rate,
        n_steps=60,
        batch_size=60,
        n_epochs=10,
        gamma=1.0,
        clip_range=0.2,
        verbose=True,
        seed=args.seed
    )

    # Evaluate policy
    eval_results = evaluate_policy(
        model=train_results['model'],
        n_components=args.n_components,
        n_episodes=100,
        seed=123,
        verbose=True
    )

    v_s0 = eval_results['mean_return']

    print("\n=== Results ===")
    print(f"Value v(s_0): {v_s0:.4f} (x 10^3 USD)")
    print(f"Value v(s_0): ${v_s0 * 1000:,.2f}")
    print(f"CPU time: {train_results['cpu_time']:.4f} seconds ({train_results['cpu_time']/60:.2f} minutes)")

    # Plot learning curve
    try:
        import matplotlib.pyplot as plt
        import os

        episode_returns = train_results['episode_returns']

        if len(episode_returns) > 100:
            # Smooth learning curve
            window = min(100, len(episode_returns) // 10)
            smoothed_returns = np.convolve(
                episode_returns,
                np.ones(window) / window,
                mode='valid'
            )

            plt.figure(figsize=(10, 6))
            plt.plot(smoothed_returns)
            plt.xlabel('Episode')
            plt.ylabel('Average Return (x 10^3 USD)')
            plt.title(f'PPO-SB3 Training Progress (N={args.n_components}, {window}-episode moving average)')
            plt.grid(True)

            # Create directory if it doesn't exist
            plot_dir = 'results/plots'
            os.makedirs(plot_dir, exist_ok=True)
            plt.savefig(os.path.join(plot_dir, f'ppo_sb3_n{args.n_components}_training.png'),
                        dpi=150, bbox_inches='tight')
            print(f"\nLearning curve saved to {plot_dir}/ppo_sb3_n{args.n_components}_training.png")
            plt.close()
    except ImportError:
        print("\nMatplotlib not available for plotting")
    except Exception as e:
        print(f"\nCould not save plot: {e}")

    # Save model
    try:
        import os
        model_dir = 'results/models'
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, f'ppo_sb3_n{args.n_components}.zip')
        train_results['model'].save(model_path)
        print(f"Model saved to {model_path}")
    except Exception as e:
        print(f"Could not save model: {e}")

    return {
        'algorithm': 'PPO-SB3',
        'n_components': args.n_components,
        'value_raw': v_s0,
        'value_usd': v_s0 * 1000,
        'cpu_time': train_results['cpu_time'],
        'episodes': train_results['episodes_completed'],
        'mean_return': eval_results['mean_return'] * 1000,
        'std_return': eval_results['std_return'] * 1000
    }


if __name__ == "__main__":
    results = main()
