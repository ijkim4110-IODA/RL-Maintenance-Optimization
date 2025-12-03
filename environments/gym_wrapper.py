"""
Gymnasium-compatible wrapper for Manufacturing Maintenance Environment
Enables use with Stable-Baselines3 and other RL libraries
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, Dict, Any
from .maintenance_environment import MaintenanceEnv


class MaintenanceGymEnv(gym.Env):
    """Gymnasium-compatible wrapper for maintenance environment."""

    metadata = {'render_modes': []}

    def __init__(
        self,
        n_components: int = 5,
        mission_duration: int = 60,
        flatten_action: bool = False
    ):
        """
        Initialize Gym environment.

        Args:
            n_components: Number of components
            mission_duration: Mission duration in days
            flatten_action: If True, use Discrete action space; if False, use MultiBinary
        """
        super().__init__()

        # Create base environment
        self.base_env = MaintenanceEnv(
            n_components=n_components,
            mission_duration=mission_duration
        )

        self.n_components = n_components
        self.mission_duration = mission_duration
        self.flatten_action = flatten_action

        # Define observation space: (X1, X2, X3, X4, X5, τ)
        # Each Xi ∈ {1,2,3,4}, τ ∈ {0,1,...,60}
        self.observation_space = spaces.Box(
            low=np.array([1] * n_components + [0]),
            high=np.array([4] * n_components + [mission_duration]),
            dtype=np.int32
        )

        # Define action space
        if flatten_action:
            # Discrete action space: 0 to 2^n_components - 1
            # Each number represents a binary maintenance decision
            self.action_space = spaces.Discrete(2 ** n_components)
        else:
            # MultiBinary action space: [a1, a2, ..., an] where ai ∈ {0,1}
            self.action_space = spaces.MultiBinary(n_components)

        # Store all possible actions
        self.all_actions = self.base_env.get_all_actions()

    def _action_to_tuple(self, action) -> Tuple[int, ...]:
        """Convert action to tuple format."""
        if self.flatten_action:
            # Convert integer to binary tuple
            return self.base_env.index_to_action(action)
        else:
            # Already in array format, convert to tuple
            return tuple(int(a) for a in action)

    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict]:
        """Reset environment to initial state."""
        super().reset(seed=seed)

        if seed is not None:
            np.random.seed(seed)

        state = self.base_env.reset()
        obs = np.array(state, dtype=np.int32)

        return obs, {}

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one time step."""
        # Convert action to tuple format
        action_tuple = self._action_to_tuple(action)

        # Execute step in base environment
        next_state, reward, done, info = self.base_env.step(action_tuple)

        # Convert state to numpy array
        obs = np.array(next_state, dtype=np.int32)

        # Gymnasium requires (obs, reward, terminated, truncated, info)
        terminated = done
        truncated = False

        return obs, reward, terminated, truncated, info

    def render(self):
        """Render environment (optional)."""
        pass

    def close(self):
        """Clean up environment."""
        pass


class FlattenedActionWrapper(gym.ActionWrapper):
    """
    Wrapper to convert MultiBinary action space to Discrete.
    Useful for algorithms that work better with discrete actions.
    """

    def __init__(self, env):
        super().__init__(env)

        if not isinstance(env.action_space, spaces.MultiBinary):
            raise ValueError("Can only wrap MultiBinary action space")

        n = env.action_space.n
        self.action_space = spaces.Discrete(2 ** n)
        self.n_components = n

    def action(self, action: int) -> np.ndarray:
        """Convert discrete action to binary array."""
        binary_action = np.zeros(self.n_components, dtype=np.int8)
        for i in range(self.n_components):
            binary_action[i] = (action >> i) & 1
        return binary_action

    def reverse_action(self, action: np.ndarray) -> int:
        """Convert binary array to discrete action."""
        return sum(int(a) * (2 ** i) for i, a in enumerate(action))


def make_env(n_components: int = 5, mission_duration: int = 60, flatten_action: bool = True):
    """
    Factory function to create maintenance environment.

    Args:
        n_components: Number of components
        mission_duration: Mission duration in days
        flatten_action: Whether to use flattened discrete action space

    Returns:
        env: Gymnasium environment
    """
    return MaintenanceGymEnv(
        n_components=n_components,
        mission_duration=mission_duration,
        flatten_action=flatten_action
    )


if __name__ == "__main__":
    # Test the wrapper
    print("=== Testing Gymnasium Wrapper ===\n")

    # Test with flattened actions
    env = make_env(n_components=5, mission_duration=60, flatten_action=True)
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    print(f"Action space type: {type(env.action_space)}")

    # Test reset
    obs, info = env.reset(seed=42)
    print(f"\nInitial observation: {obs}")
    print(f"Observation shape: {obs.shape}")

    # Test step
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"\nAfter step:")
    print(f"  Action: {action}")
    print(f"  Observation: {obs}")
    print(f"  Reward: {reward:.4f}")
    print(f"  Terminated: {terminated}")
    print(f"  Info: {info}")

    # Test episode
    print("\n=== Testing Full Episode (first 5 steps) ===")
    env = make_env(n_components=5, mission_duration=60, flatten_action=True)
    obs, _ = env.reset(seed=42)

    for t in range(5):
        action = 0  # Do nothing
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Step {t+1}: obs={obs}, reward={reward:.4f}, done={terminated}")

        if terminated:
            break

    print("\n✓ Gymnasium wrapper working correctly!")
