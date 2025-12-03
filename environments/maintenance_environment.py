"""
Manufacturing System Condition-Based Maintenance Environment
Case Study 2 from "Reinforcement Learning in Reliability and Maintenance Optimization"

State: s_t = (X_1,t, X_2,t, X_3,t, X_4,t, X_5,t, τ_t)
  - X_k,t: degradation state of component k (1=failed to 4=perfect)
  - τ_t: remaining time (days)

Actions: a_t = (a_1, a_2, a_3, a_4, a_5) where a_k ∈ {0=do nothing, 1=maintain}

System structure: G_t = min(G_{1,t} + G_{2,t}, G_{3,t} + G_{4,t}, G_{5,t})
  - Station 1: Components 1-2 in parallel
  - Station 2: Components 3-4 in parallel
  - Assembly: Component 5
  - System output = min of all three stages
"""

import numpy as np
from typing import Tuple, List, Dict
from itertools import product


class MaintenanceEnv:
    """Environment for manufacturing system maintenance problem."""

    def __init__(
        self,
        n_components: int = 5,
        mission_duration: int = 60,  # days
        profit_rate: float = 1.0,    # × 10³ USD per batch
        setup_cost: float = 3.0,     # × 10³ USD
        init_states: Tuple[int, ...] = (4, 4, 4, 4, 4),
    ):
        """
        Initialize maintenance environment.

        Args:
            n_components: Number of components (default: 5)
            mission_duration: Mission duration in days (default: 60)
            profit_rate: Profit per batch produced (× 10³ USD)
            setup_cost: Setup cost for maintenance (× 10³ USD, charged once if any maintenance)
            init_states: Initial degradation states for each component
        """
        self.n_components = n_components
        self.mission_duration = mission_duration
        self.profit_rate = profit_rate
        self.setup_cost = setup_cost
        self.init_states = init_states

        # Performance capacities (batches/day) from paper Table 2
        # Processing components (1-4): [0, 2, 3, 4] for states [1, 2, 3, 4]
        # Assembly component (5): [0, 4, 6, 8] for states [1, 2, 3, 4]
        self.performance_capacity = {
            1: np.array([0, 2, 3, 4]),
            2: np.array([0, 2, 3, 4]),
            3: np.array([0, 2, 3, 4]),
            4: np.array([0, 2, 3, 4]),
            5: np.array([0, 4, 6, 8])
        }

        # Transition matrices from paper Table 2
        self.trans_matrices = self._get_transition_matrices()

        # Maintenance costs from paper Table 3 (× 10³ USD)
        # [Corrective, Preventive] for each component
        self.maintenance_costs = {
            1: np.array([5.0, 3.0]),
            2: np.array([5.0, 2.5]),
            3: np.array([6.0, 3.5]),
            4: np.array([4.0, 2.0]),
            5: np.array([9.0, 5.0])
        }

        # State and action spaces
        self.n_degradation_states = 4  # 1=failed, 2, 3, 4=perfect
        self.state_space_size = (self.n_degradation_states ** n_components) * (mission_duration + 1)
        self.action_space_size = 2 ** n_components

        # Current state
        self.current_state = None

    def _get_transition_matrices(self) -> Dict[int, np.ndarray]:
        """
        Get transition probability matrices for all components.
        From paper Table 2.
        """
        matrices = {
            1: np.array([
                [1.00, 0.00, 0.00, 0.00],
                [0.20, 0.80, 0.00, 0.00],
                [0.05, 0.10, 0.85, 0.00],
                [0.02, 0.03, 0.05, 0.90]
            ]),
            2: np.array([
                [1.00, 0.00, 0.00, 0.00],
                [0.25, 0.75, 0.00, 0.00],
                [0.10, 0.10, 0.80, 0.00],
                [0.02, 0.03, 0.05, 0.90]
            ]),
            3: np.array([
                [1.00, 0.00, 0.00, 0.00],
                [0.15, 0.85, 0.00, 0.00],
                [0.05, 0.10, 0.85, 0.00],
                [0.00, 0.04, 0.06, 0.90]
            ]),
            4: np.array([
                [1.00, 0.00, 0.00, 0.00],
                [0.25, 0.75, 0.00, 0.00],
                [0.10, 0.12, 0.78, 0.00],
                [0.05, 0.05, 0.05, 0.85]
            ]),
            5: np.array([
                [1.00, 0.00, 0.00, 0.00],
                [0.15, 0.85, 0.00, 0.00],
                [0.05, 0.05, 0.90, 0.00],
                [0.00, 0.03, 0.05, 0.92]
            ])
        }
        return matrices

    def reset(self) -> Tuple:
        """
        Reset environment to initial state.

        Returns:
            state: (X_1, X_2, X_3, X_4, X_5, τ) - all components perfect, full time remaining
        """
        self.current_state = self.init_states + (self.mission_duration,)
        return self.current_state

    def step(self, action: Tuple[int, ...]) -> Tuple[Tuple, float, bool, Dict]:
        """
        Execute one time step.

        Args:
            action: (a_1, a_2, a_3, a_4, a_5) where a_k ∈ {0, 1}

        Returns:
            next_state: (X_1, ..., X_5, τ)
            reward: Immediate reward (× 10³ USD)
            done: Whether episode has terminated
            info: Additional information
        """
        # Extract current state
        *component_states, remaining_time = self.current_state

        # Check if mission completed
        if remaining_time == 0:
            return self.current_state, 0.0, True, {'reason': 'mission_complete'}

        # Apply maintenance and compute costs
        next_component_states, maintenance_cost = self._apply_maintenance(
            component_states, action
        )

        # Compute system performance AFTER maintenance
        system_performance = self._compute_system_performance(next_component_states)

        # Natural degradation (transition to next states)
        next_component_states = self._apply_degradation(next_component_states)

        # Compute reward
        production_profit = system_performance * self.profit_rate
        reward = production_profit - maintenance_cost

        # Update time
        next_remaining_time = remaining_time - 1

        # Update state
        next_state = tuple(next_component_states) + (next_remaining_time,)
        self.current_state = next_state

        done = (next_remaining_time == 0)

        return next_state, reward, done, {'production': system_performance, 'cost': maintenance_cost}

    def _compute_system_performance(self, component_states: List[int]) -> float:
        """
        Compute system performance using structure function.

        For N=5 (full system): G_t = min(G_1,t + G_2,t, G_3,t + G_4,t, G_5,t)
        For N=2: G_t = min(G_1,t, G_2,t) (series)
        For N=3: G_t = min(G_1,t + G_2,t, G_3,t)
        For N=4: G_t = min(G_1,t + G_2,t, G_3,t + G_4,t)
        """
        # Performance of each component (states are 1-indexed in array)
        G = [self.performance_capacity[k+1][state-1] for k, state in enumerate(component_states)]

        if self.n_components == 2:
            # Two components in series
            return min(G[0], G[1])
        elif self.n_components == 3:
            # Two in parallel + one assembly
            return min(G[0] + G[1], G[2])
        elif self.n_components == 4:
            # Two stations with parallel components
            station1_performance = G[0] + G[1]
            station2_performance = G[2] + G[3]
            return min(station1_performance, station2_performance)
        elif self.n_components == 5:
            # Full system: two stations + assembly
            station1_performance = G[0] + G[1]
            station2_performance = G[2] + G[3]
            assembly_performance = G[4]
            return min(station1_performance, station2_performance, assembly_performance)
        else:
            # General case: sum all components (simple parallel system)
            return sum(G)

    def _apply_maintenance(
        self, component_states: List[int], action: Tuple[int, ...]
    ) -> Tuple[List[int], float]:
        """
        Apply maintenance actions and compute costs.

        Args:
            component_states: Current degradation states
            action: Maintenance actions for each component

        Returns:
            next_states: States after maintenance
            total_cost: Total maintenance cost (× 10³ USD)
        """
        next_states = list(component_states)
        total_cost = 0.0

        # Check if any maintenance is performed
        any_maintenance = any(action)

        # If any maintenance, pay setup cost once
        if any_maintenance:
            total_cost += self.setup_cost

        # Apply maintenance to each component
        for k, (state, a) in enumerate(zip(component_states, action), start=1):
            if a == 1:  # Maintain this component
                if state == 1:
                    # Corrective maintenance (component failed)
                    cost = self.maintenance_costs[k][0]
                else:
                    # Preventive maintenance (component operational)
                    cost = self.maintenance_costs[k][1]

                total_cost += cost
                next_states[k-1] = 4  # Restore to perfect condition

        return next_states, total_cost

    def _apply_degradation(self, component_states: List[int]) -> List[int]:
        """
        Apply natural degradation using transition matrices.

        Args:
            component_states: Current states

        Returns:
            next_states: States after degradation
        """
        next_states = []

        for k, state in enumerate(component_states, start=1):
            # Sample next state from transition matrix
            # States are 1-indexed, matrices are 0-indexed
            trans_probs = self.trans_matrices[k][state - 1]
            next_state = np.random.choice([1, 2, 3, 4], p=trans_probs)
            next_states.append(next_state)

        return next_states

    def state_to_index(self, state: Tuple) -> int:
        """Convert state tuple to unique index."""
        *component_states, remaining_time = state

        # Encode component states as base-4 number (states 1-4 -> 0-3)
        component_index = 0
        for i, s in enumerate(component_states):
            component_index += (s - 1) * (self.n_degradation_states ** i)

        # Combine with time
        index = component_index * (self.mission_duration + 1) + remaining_time

        return index

    def index_to_state(self, index: int) -> Tuple:
        """Convert index back to state tuple."""
        # Extract time
        remaining_time = index % (self.mission_duration + 1)
        component_index = index // (self.mission_duration + 1)

        # Decode component states from base-4
        component_states = []
        for _ in range(self.n_components):
            state = (component_index % self.n_degradation_states) + 1
            component_states.append(state)
            component_index //= self.n_degradation_states

        return tuple(component_states) + (remaining_time,)

    def action_to_index(self, action: Tuple[int, ...]) -> int:
        """Convert action tuple to unique index."""
        index = 0
        for i, a in enumerate(action):
            index += a * (2 ** i)
        return index

    def index_to_action(self, index: int) -> Tuple[int, ...]:
        """Convert index back to action tuple."""
        action = []
        for _ in range(self.n_components):
            action.append(index % 2)
            index //= 2
        return tuple(action)

    def get_all_actions(self) -> List[Tuple[int, ...]]:
        """Get all possible actions."""
        return list(product([0, 1], repeat=self.n_components))


def test_environment():
    """Test the maintenance environment."""
    env = MaintenanceEnv()

    print("=== Manufacturing System Maintenance Environment Test ===")
    print(f"Number of components: {env.n_components}")
    print(f"Mission duration: {env.mission_duration} days")
    print(f"State space size: {env.state_space_size:,}")
    print(f"Action space size: {env.action_space_size}")
    print(f"Initial state: {env.reset()}")
    print()

    # Test sample trajectory
    np.random.seed(42)
    state = env.reset()
    total_reward = 0

    print("Sample trajectory (first 10 steps):")
    for t in range(10):
        # Random action (mostly do nothing, occasionally maintain)
        action = tuple(np.random.choice([0, 1], size=env.n_components, p=[0.9, 0.1]))

        next_state, reward, done, info = env.step(action)
        total_reward += reward

        print(f"Day {t+1}: states={state[:5]}, time={state[5]}, action={action}, "
              f"reward={reward:.2f}, production={info['production']}, cost={info['cost']:.2f}")

        if done:
            break

        state = next_state

    print(f"\nTotal reward (first 10 days): {total_reward:.2f} (x 10^3 USD) = ${total_reward * 1000:,.0f}")

    # Test system structure function
    print("\n=== Testing System Structure Function ===")
    test_states = [
        (4, 4, 4, 4, 4),  # All perfect
        (3, 3, 3, 3, 3),  # All degraded
        (4, 1, 4, 4, 4),  # One component in station 1 failed
        (4, 4, 4, 4, 1),  # Assembly failed
    ]

    for states in test_states:
        perf = env._compute_system_performance(list(states))
        print(f"States {states}: System performance = {perf} batches/day")


if __name__ == "__main__":
    test_environment()
