# environment.py
import numpy as np
from typing import Tuple, Optional

class DynamicGridWorld:
    def __init__(self, size: int = 5):
        self.size = size
        self.start_pos = (1, 0)
        self.obstacles = [(3,2), (4,2)]
        self.special_pos = (3, 1)
        self.teleport_target = (3, 3)

        self.goal_pos = (4, 4)  # sera écrasé dans reset selon le mode
        self.actions = [(0, -1), (0, 1), (-1, 0), (1, 0)]  # haut, bas, gauche, droite (y,x)
        self.action_space_size = 4

    def set_goal(self, goal: Tuple[int, int]):
        if goal in self.obstacles or goal == self.start_pos:
            raise ValueError("Goal ne peut pas être sur un obstacle ou le départ")
        self.goal_pos = goal

    def reset(self, goal: Optional[Tuple[int, int]] = None) -> Tuple[int, int]:
        if goal is not None:
            self.set_goal(goal)
        return self.start_pos

    def is_terminal(self, state: Tuple[int, int]) -> bool:
        return state == self.goal_pos

    def step(self, state: Tuple[int, int], action: int) -> Tuple[Tuple[int, int], float, bool]:
        x, y = state
        dx, dy = self.actions[action]
        nx, ny = x + dx, y + dy

        nx = np.clip(nx, 0, self.size - 1)
        ny = np.clip(ny, 0, self.size - 1)

        if (nx, ny) in self.obstacles:
            return state, -2.0, False  # pénalité + reste sur place

        reward = -1.0
        done = False

        # Téléportation spéciale
        if (nx, ny) == self.special_pos:
            nx, ny = self.teleport_target
            reward += 5.0

        # Goal atteint ?
        if (nx, ny) == self.goal_pos:
            reward += 10.0
            done = True

        # Shaping reward (distance Manhattan)
        old_dist = abs(self.goal_pos[0] - x) + abs(self.goal_pos[1] - y)
        new_dist = abs(self.goal_pos[0] - nx) + abs(self.goal_pos[1] - ny)
        if new_dist < old_dist:
            reward += 0.5

        return (nx, ny), reward, done

    # Pour le scénario 3 : déplacer le goal pendant l'épisode
    def move_goal_randomly(self, exclude_positions=None):
        if exclude_positions is None:
            exclude_positions = self.obstacles + [self.start_pos]
        candidates = [(x, y) for x in range(5) for y in range(5) if (x, y) not in exclude_positions]
        self.goal_pos = candidates[np.random.randint(len(candidates))]