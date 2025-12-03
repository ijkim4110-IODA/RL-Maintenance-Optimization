"""
Q-Learning for Manufacturing System Maintenance
Tabular RL approach with epsilon-greedy exploration
"""

import numpy as np
import time
import argparse
from typing import Dict
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environments.maintenance_environment import MaintenanceEnv


def train_q_learning(
    n_components: int = 5,
    n_episodes: int = 200000,
    learning_rate: float = 1.0,
    gamma: float = 1.0,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.1,
    epsilon_decay: float = 0.999975,
    use_adaptive_lr: bool = True,
    optimistic_init: float = 0.0,
    verbose: bool = True,
    seed: int = 42,
    use_tensorboard: bool = True
) -> Dict:
    """
    Train Q-Learning agent with improved convergence.

    Args:
        n_components: Number of components
        n_episodes: Number of training episodes
        learning_rate: Base learning rate (alpha_0)
        gamma: Discount factor
        epsilon_start: Initial exploration rate
        epsilon_end: Final exploration rate
        epsilon_decay: Epsilon decay rate per episode
        use_adaptive_lr: Use state-action dependent learning rate (recommended)
        optimistic_init: Initial Q-value (0 or positive for optimistic initialization)
        verbose: Print progress
        seed: Random seed
        use_tensorboard: Enable TensorBoard logging

    Returns:
        results: Training results
    """
    if verbose:
        print("=== Q-Learning Training (Improved) ===")
        print(f"Components: {n_components}")
        print(f"Episodes: {n_episodes}")
        print(f"Learning rate: {learning_rate} (base)" + (" - adaptive" if use_adaptive_lr else " - fixed"))
        print(f"Gamma: {gamma}")
        print(f"Epsilon: {epsilon_start} -> {epsilon_end} (decay={epsilon_decay})")
        print(f"Optimistic init: {optimistic_init}")
        print()

    # Setup TensorBoard logging
    writer = None
    if use_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   'logs', f'qlearning_n{n_components}')
            writer = SummaryWriter(log_dir=log_dir)
            if verbose:
                print(f"TensorBoard logging enabled: {log_dir}")
                print(f"Run: tensorboard --logdir logs/")
                print()
        except ImportError:
            if verbose:
                print("Warning: tensorboard not available")
            writer = None

    # Create environment
    env = MaintenanceEnv(n_components=n_components)

    # Get dimensions
    state_space_size = env.state_space_size
    action_space_size = env.action_space_size
    all_actions = env.get_all_actions()

    if verbose:
        print(f"State space size: {state_space_size:,}")
        print(f"Action space size: {action_space_size}")
        print(f"Q-table size: {state_space_size * action_space_size:,} entries "
              f"(~{state_space_size * action_space_size * 8 / 1e6:.1f} MB)")
        print()

    # Initialize Q-table with optimistic values
    Q = np.full((state_space_size, action_space_size), optimistic_init, dtype=np.float64)

    # Track visit counts for adaptive learning rate
    visit_count = np.zeros((state_space_size, action_space_size), dtype=np.int32)

    # Set seed
    np.random.seed(seed)

    # Training metrics
    episode_returns = []
    epsilon = epsilon_start

    start_time = time.time()

    # Training loop
    for episode in range(n_episodes):
        state = env.reset()
        state_idx = env.state_to_index(state)
        episode_return = 0
        done = False

        while not done:
            # Epsilon-greedy action selection
            if np.random.random() < epsilon:
                action_idx = np.random.randint(action_space_size)
            else:
                action_idx = np.argmax(Q[state_idx])

            action = all_actions[action_idx]

            # Take action
            next_state, reward, done, _ = env.step(action)
            next_state_idx = env.state_to_index(next_state)
            episode_return += reward

            # Update visit count
            visit_count[state_idx, action_idx] += 1

            # Compute adaptive learning rate
            if use_adaptive_lr:
                # Robbins-Monro: alpha = alpha_0 / (1 + visit_count)
                alpha = learning_rate / (1.0 + visit_count[state_idx, action_idx])
            else:
                alpha = learning_rate

            # Q-Learning update
            if not done:
                td_target = reward + gamma * np.max(Q[next_state_idx])
            else:
                td_target = reward

            td_error = td_target - Q[state_idx, action_idx]
            Q[state_idx, action_idx] += alpha * td_error

            state_idx = next_state_idx

        episode_returns.append(episode_return)

        # Decay epsilon
        epsilon = max(epsilon_end, epsilon * epsilon_decay)

        # Log to TensorBoard
        if writer is not None:
            writer.add_scalar('train/episode_return', episode_return, episode)
            writer.add_scalar('train/epsilon', epsilon, episode)
            if episode % 100 == 0:
                mean_return = np.mean(episode_returns[-100:])
                writer.add_scalar('train/mean_return_100ep', mean_return, episode)

        # Print progress
        if verbose and (episode + 1) % 1000 == 0:
            mean_return = np.mean(episode_returns[-100:])
            print(f"Episode {episode + 1}/{n_episodes}: "
                  f"Mean return (last 100) = {mean_return:.4f} (x 10^3), "
                  f"Epsilon = {epsilon:.4f}")

    cpu_time = time.time() - start_time

    if writer is not None:
        writer.close()

    # Calculate time metrics
    total_steps = n_episodes * 60  # Approximate
    fps = total_steps / cpu_time if cpu_time > 0 else 0
    time_per_episode = cpu_time / n_episodes

    if verbose:
        print(f"\n{'='*60}")
        print("TRAINING TIME METRICS")
        print(f"{'='*60}")
        print(f"Total training time:     {cpu_time:.4f} seconds ({cpu_time/60:.2f} minutes)")
        print(f"Episodes completed:      {n_episodes}")
        print(f"Time per episode:        {time_per_episode:.4f} seconds")
        print(f"Sampling speed (FPS):    {fps:.2f} frames/second")
        print(f"Total timesteps:         {total_steps:,}")
        print(f"{'='*60}\n")

    return {
        'Q': Q,
        'episode_returns': episode_returns,
        'cpu_time': cpu_time,
        'episodes_completed': n_episodes,
        'time_per_episode': time_per_episode,
        'fps': fps,
        'total_steps': total_steps,
        'all_actions': all_actions
    }


def evaluate_policy(
    Q: np.ndarray,
    all_actions: list,
    n_components: int = 5,
    n_episodes: int = 100,
    seed: int = 123,
    verbose: bool = True
) -> Dict:
    """
    Evaluate Q-Learning policy.

    Args:
        Q: Q-table
        all_actions: List of all actions
        n_components: Number of components
        n_episodes: Number of evaluation episodes
        seed: Random seed
        verbose: Print results

    Returns:
        results: Evaluation metrics
    """
    env = MaintenanceEnv(n_components=n_components)

    returns = []
    np.random.seed(seed)

    for episode in range(n_episodes):
        state = env.reset()
        episode_return = 0
        done = False

        while not done:
            state_idx = env.state_to_index(state)
            action_idx = np.argmax(Q[state_idx])
            action = all_actions[action_idx]

            state, reward, done, _ = env.step(action)
            episode_return += reward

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
    """Run Q-Learning training and evaluation."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_components', type=int, default=5,
                        help='Number of components (default=5)')
    parser.add_argument('--n_episodes', type=int, default=200000,
                        help='Number of training episodes (default=200000)')
    parser.add_argument('--learning_rate', type=float, default=0.1,
                        help='Learning rate (default=0.1)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default=42)')
    args = parser.parse_args()

    print(f"=== Q-Learning for Maintenance (N={args.n_components}) ===\n")

    # Train Q-Learning with adaptive learning rate for convergence
    train_results = train_q_learning(
        n_components=args.n_components,
        n_episodes=args.n_episodes,
        learning_rate=1.0,  # High initial LR (will decay adaptively)
        gamma=1.0,
        epsilon_start=1.0,
        epsilon_end=0.01,  # Lower epsilon for better exploitation at the end
        epsilon_decay=0.99995,  # Slower decay for thorough exploration
        use_adaptive_lr=True,  # Use Robbins-Monro adaptive LR for convergence
        optimistic_init=0.0,  # Neutral initialization
        verbose=True,
        seed=args.seed
    )

    # Evaluate policy
    eval_results = evaluate_policy(
        Q=train_results['Q'],
        all_actions=train_results['all_actions'],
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

    return {
        'algorithm': 'Q-Learning',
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
