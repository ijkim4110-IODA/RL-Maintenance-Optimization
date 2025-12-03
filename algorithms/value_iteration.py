"""
Value Iteration for Manufacturing System Maintenance
Dynamic programming approach for finite-horizon problem

WARNING: For N=5 components, this takes ~6,053 seconds (1.7 hours) according to paper.
Consider running with fewer components for testing (N=2 or N=3).
"""

import numpy as np
import time
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environments.maintenance_environment import MaintenanceEnv
from typing import Dict, Tuple


class MaintenanceValueIteration:
    """Value Iteration solver for maintenance problem."""

    def __init__(
        self,
        env: MaintenanceEnv,
        threshold: float = 0.001,
        verbose: bool = True
    ):
        """
        Initialize Value Iteration solver.

        Args:
            env: Maintenance environment
            threshold: Convergence threshold
            verbose: Print progress
        """
        self.env = env
        self.threshold = threshold
        self.verbose = verbose

        # State space dimensions
        self.n_components = env.n_components
        self.n_degradation_states = env.n_degradation_states
        self.mission_duration = env.mission_duration

        # All possible actions
        self.all_actions = env.get_all_actions()
        self.n_actions = len(self.all_actions)

        # Value function: V[state_index]
        # State space: 4^n_components × (mission_duration + 1)
        n_component_states = self.n_degradation_states ** self.n_components
        n_time_states = self.mission_duration + 1
        self.total_states = n_component_states * n_time_states

        self.V = np.zeros(self.total_states)
        self.policy = np.zeros(self.total_states, dtype=int)

        self.iterations = 0
        self.cpu_time = 0

        if verbose:
            print(f"=== Value Iteration Initialization ===")
            print(f"Components: {self.n_components}")
            print(f"Degradation states per component: {self.n_degradation_states}")
            print(f"Component state combinations: {n_component_states:,}")
            print(f"Time states: {n_time_states}")
            print(f"Total states: {self.total_states:,}")
            print(f"Actions: {self.n_actions}")
            print(f"State-action pairs: {self.total_states * self.n_actions:,}")

    def solve(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Solve using backward induction (time-based).

        Returns:
            V: Optimal value function
            policy: Optimal policy
        """
        start_time = time.time()

        if self.verbose:
            print("\n=== Starting Backward Induction ===")
            print("Processing time steps from 0 to T...")

        # Backward induction: iterate from terminal state to initial state
        # Start from remaining_time=0 (terminal), go to remaining_time=T (initial)
        for time_step in range(0, self.mission_duration + 1):
            if self.verbose:
                elapsed = time.time() - start_time
                print(f"Time step {time_step}/{self.mission_duration} (elapsed: {elapsed:.1f}s)")

            # Update all states at this time step
            n_component_states = self.n_degradation_states ** self.n_components
            
            for comp_state_idx in range(n_component_states):
                # Convert component state index to actual state
                component_states = self._index_to_component_states(comp_state_idx)
                state = tuple(component_states) + (time_step,)
                state_idx = self.env.state_to_index(state)
                
                self._update_state_value(state_idx)

        self.iterations = self.mission_duration + 1
        self.cpu_time = time.time() - start_time

        if self.verbose:
            print(f"\nBackward induction completed in {self.iterations} time steps")
            print(f"CPU time: {self.cpu_time:.4f} seconds ({self.cpu_time/60:.2f} minutes)")

        return self.V, self.policy
    
    def _index_to_component_states(self, idx: int) -> list:
        """Convert component state index to list of component states."""
        states = []
        for _ in range(self.n_components):
            states.append((idx % self.n_degradation_states) + 1)
            idx //= self.n_degradation_states
        return states

    def _update_state_value(self, state_idx: int):
        """Update value function for a single state."""
        # Convert index to state
        state = self.env.index_to_state(state_idx)
        *component_states, remaining_time = state

        # Terminal state: no time remaining
        if remaining_time == 0:
            self.V[state_idx] = 0.0
            self.policy[state_idx] = 0  # Do nothing
            return

        # Try all actions and find the best
        best_value = -float('inf')
        best_action_idx = 0

        for action_idx, action in enumerate(self.all_actions):
            value = self._compute_action_value(state, action)

            if value > best_value:
                best_value = value
                best_action_idx = action_idx

        self.V[state_idx] = best_value
        self.policy[state_idx] = best_action_idx

    def _compute_action_value(self, state: Tuple, action: Tuple[int, ...]) -> float:
        """
        Compute Q(s, a) = immediate reward + expected future value.

        This requires computing the expectation over all possible next states
        due to stochastic degradation.
        """
        *component_states, remaining_time = state

        # Apply maintenance and get costs
        states_after_maintenance, maintenance_cost = self.env._apply_maintenance(component_states, action)

        # Compute system performance AFTER maintenance (matches environment behavior)
        system_performance = self.env._compute_system_performance(states_after_maintenance)
        production_profit = system_performance * self.env.profit_rate

        # Immediate reward: production profit (after maintenance) - maintenance cost
        immediate_reward = production_profit - maintenance_cost

        # Compute expected future value over all possible next states
        # This is expensive: need to enumerate all 4^n_components possible next states

        # Compute expectation over degradation outcomes
        expected_future_value = self._compute_expected_future_value(
            states_after_maintenance, remaining_time - 1
        )

        return immediate_reward + expected_future_value

    def _compute_expected_future_value(
        self, component_states: list, next_remaining_time: int
    ) -> float:
        """
        Compute expected future value over stochastic degradation transitions.

        E[V(s')] = sum over all possible next states of P(s'|s) * V(s')
        """
        if next_remaining_time < 0:
            return 0.0

        # For each component, we have 4 possible next states
        # Total combinations: 4^n_components

        # Use recursive enumeration for exact computation
        expected_value = self._enumerate_transitions(
            component_states, 0, 1.0, next_remaining_time
        )

        return expected_value

    def _enumerate_transitions(
        self,
        current_states: list,
        component_idx: int,
        prob_so_far: float,
        remaining_time: int
    ) -> float:
        """
        Recursively enumerate all possible degradation transitions.

        Args:
            current_states: Current component states
            component_idx: Index of component being processed
            prob_so_far: Cumulative probability of this path
            remaining_time: Time remaining

        Returns:
            Expected value for this branch
        """
        # Base case: processed all components
        if component_idx == self.n_components:
            # Look up value for this next state
            next_state = tuple(current_states) + (remaining_time,)
            next_state_idx = self.env.state_to_index(next_state)
            return prob_so_far * self.V[next_state_idx]

        # Recursive case: enumerate transitions for current component
        current_comp_state = current_states[component_idx]
        trans_probs = self.env.trans_matrices[component_idx + 1][current_comp_state - 1]

        expected_value = 0.0

        for next_comp_state in [1, 2, 3, 4]:
            prob = trans_probs[next_comp_state - 1]

            if prob > 0:
                # Create new state with this component's next state
                new_states = current_states.copy()
                new_states[component_idx] = next_comp_state

                # Recurse
                expected_value += self._enumerate_transitions(
                    new_states, component_idx + 1, prob_so_far * prob, remaining_time
                )

        return expected_value

    def get_action(self, state: Tuple) -> Tuple[int, ...]:
        """Get optimal action for a state."""
        state_idx = self.env.state_to_index(state)
        action_idx = self.policy[state_idx]
        return self.all_actions[action_idx]

    def evaluate_policy(self, n_episodes: int = 100, seed: int = 42) -> Dict:
        """
        Evaluate the learned policy through simulation.

        Args:
            n_episodes: Number of episodes to simulate
            seed: Random seed

        Returns:
            results: Evaluation metrics
        """
        np.random.seed(seed)
        returns = []

        for _ in range(n_episodes):
            state = self.env.reset()
            episode_return = 0
            done = False

            while not done:
                action = self.get_action(state)
                state, reward, done, _ = self.env.step(action)
                episode_return += reward

            returns.append(episode_return)

        return {
            'mean_return': np.mean(returns),
            'std_return': np.std(returns),
            'min_return': np.min(returns),
            'max_return': np.max(returns),
            'n_episodes': n_episodes
        }


def main():
    """Run Value Iteration on maintenance problem with N=5 components."""
    # Fixed configuration for N=5
    n_components = 5
    mission_duration = 60

    print(f"=== Value Iteration for Maintenance (N={n_components}) ===\n")

    # Create environment (N=5 full system)
    env = MaintenanceEnv(n_components=n_components, mission_duration=mission_duration)

    # Solve with Value Iteration
    solver = MaintenanceValueIteration(env, threshold=0.001, verbose=True)
    V, policy = solver.solve()

    # Evaluate policy
    eval_results = solver.evaluate_policy(n_episodes=100, seed=123)
    
    v_s0 = eval_results['mean_return']

    print("\n=== Results ===")
    print(f"Value v(s_0): {v_s0:.4f} (x 10^3 USD)")
    print(f"Value v(s_0): ${v_s0 * 1000:,.2f}")
    print(f"CPU time: {solver.cpu_time:.4f} seconds ({solver.cpu_time/60:.2f} minutes)")

    return {
        'algorithm': 'Value Iteration',
        'n_components': n_components,
        'value_raw': v_s0,
        'value_usd': v_s0 * 1000,
        'cpu_time': solver.cpu_time,
        'iterations': solver.iterations,
        'mean_return': eval_results['mean_return'] * 1000,
        'std_return': eval_results['std_return'] * 1000
    }


if __name__ == "__main__":
    results = main()
