# agent.py
import random
from typing import Dict, Tuple, List

class QLearningAgent:
    def __init__(self, env, alpha: float = 0.1, gamma: float = 0.95, epsilon: float = 0.8):
        self.env = env
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

        # Q-table : état (x,y) → [Q0, Q1, Q2, Q3]
        self.Q: Dict[Tuple[int, int], List[float]] = {
            (x, y): [0.0] * env.action_space_size
            for x in range(env.size) for y in range(env.size)
        }

    def choose_action(self, state: Tuple[int, int]) -> int:
        if random.random() < self.epsilon:
            return random.randint(0, self.env.action_space_size - 1)
        return int(max(range(4), key=lambda a: self.Q[state][a]))

    def update(self, state, action, reward, next_state, done):
        if done and next_state == self.env.goal_pos:
            target = reward
        else:
            target = reward + self.gamma * max(self.Q[next_state])
        self.Q[state][action] += self.alpha * (target - self.Q[state][action])

    def decay_epsilon(self, decay_rate=0.995, min_epsilon=0.01):
        self.epsilon = max(min_epsilon, self.epsilon * decay_rate)

    def get_state_values(self):
        """Retourne la valeur max Q par état pour visualisation"""
        values = [[0.0] * self.env.size for _ in range(self.env.size)]
        for (x, y), qvals in self.Q.items():
            values[y][x] = max(qvals)
        return values