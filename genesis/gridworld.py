"""Idea 2 — Embodiment: a simple gridworld that gives the brain a body.

Meaning can't come from text alone. "Hot" means nothing unless you've been burned. This
module provides a tiny 2D world where the brain controls an agent that can move, touch,
and experience consequences.

The world contains:
  * **Food** (green) — touching it gives a positive reward signal
  * **Fire** (red) — touching it gives a negative pain signal
  * **Walls** — impassable obstacles
  * **Novel objects** (blue) — touching gives a novelty signal but no reward/pain
  * **Empty space** — the agent can move freely

The agent has a local visual field (5x5 grid centered on itself) encoded as a sensory
input vector. Actions are: up, down, left, right, stay. The brain's prefrontal output
is decoded into an action.

The sensorimotor loop closes: the brain sees the world, decides an action, experiences
consequences, and the dopamine/pain signals modulate learning.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from .config import Config


# Cell types
EMPTY = 0
WALL = 1
FOOD = 2
FIRE = 3
NOVEL = 4
AGENT = 5

CELL_NAMES = {EMPTY: ".", WALL: "#", FOOD: "F", FIRE: "X", NOVEL: "?", AGENT: "@"}

# Actions
UP, DOWN, LEFT, RIGHT, STAY = 0, 1, 2, 3, 4
ACTION_NAMES = {UP: "up", DOWN: "down", LEFT: "left", RIGHT: "right", STAY: "stay"}
ACTION_DELTAS = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1), STAY: (0, 0)}


@dataclass
class SensoryExperience:
    visual_field: torch.Tensor
    reward: float
    pain: float
    novelty_signal: float
    action_taken: int
    position: Tuple[int, int]


class GridWorld:
    """A small 2D grid environment the brain can inhabit."""

    def __init__(self, cfg: Config, width: int = 12, height: int = 12, seed: int = 42):
        self.cfg = cfg
        self.width = width
        self.height = height
        self.device = cfg.device
        self.rng = random.Random(seed)

        self.grid = [[EMPTY] * width for _ in range(height)]
        self.agent_pos = (height // 2, width // 2)
        self.step_count = 0
        self.total_reward = 0.0
        self.total_pain = 0.0

        self._populate(seed)

    def _populate(self, seed: int) -> None:
        """Scatter objects around the world."""
        rng = random.Random(seed)
        for _ in range(8):
            r, c = rng.randint(1, self.height - 2), rng.randint(1, self.width - 2)
            if (r, c) != self.agent_pos:
                self.grid[r][c] = WALL
        for _ in range(5):
            r, c = self._random_empty(rng)
            self.grid[r][c] = FOOD
        for _ in range(3):
            r, c = self._random_empty(rng)
            self.grid[r][c] = FIRE
        for _ in range(4):
            r, c = self._random_empty(rng)
            self.grid[r][c] = NOVEL

    def _random_empty(self, rng: random.Random) -> Tuple[int, int]:
        for _ in range(100):
            r = rng.randint(0, self.height - 1)
            c = rng.randint(0, self.width - 1)
            if self.grid[r][c] == EMPTY and (r, c) != self.agent_pos:
                return (r, c)
        return (0, 0)

    def visual_field(self, radius: int = 2) -> torch.Tensor:
        """Return the agent's local view as a flat tensor.

        The visual field is a (2*radius+1)^2 * 6 tensor: for each cell in the local
        window, a one-hot encoding of the cell type (6 types).
        """
        ar, ac = self.agent_pos
        size = 2 * radius + 1
        field = torch.zeros(size * size * 6, device=self.device)
        idx = 0
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                r, c = ar + dr, ac + dc
                if 0 <= r < self.height and 0 <= c < self.width:
                    cell = self.grid[r][c]
                    if (r, c) == self.agent_pos:
                        cell = AGENT
                else:
                    cell = WALL
                field[idx * 6 + cell] = 1.0
                idx += 1
        return field

    def step(self, action: int) -> SensoryExperience:
        """Execute an action and return the sensory experience."""
        self.step_count += 1
        dr, dc = ACTION_DELTAS.get(action, (0, 0))
        ar, ac = self.agent_pos
        nr, nc = ar + dr, ac + dc

        reward = 0.0
        pain = 0.0
        novelty_signal = 0.0

        if 0 <= nr < self.height and 0 <= nc < self.width and self.grid[nr][nc] != WALL:
            self.agent_pos = (nr, nc)
            cell = self.grid[nr][nc]
            if cell == FOOD:
                reward = 1.0
                self.grid[nr][nc] = EMPTY
                # Respawn food elsewhere
                r, c = self._random_empty(self.rng)
                self.grid[r][c] = FOOD
            elif cell == FIRE:
                pain = 1.0
            elif cell == NOVEL:
                novelty_signal = 1.0
                self.grid[nr][nc] = EMPTY
                r, c = self._random_empty(self.rng)
                self.grid[r][c] = NOVEL

        self.total_reward += reward
        self.total_pain += pain

        return SensoryExperience(
            visual_field=self.visual_field(),
            reward=reward,
            pain=pain,
            novelty_signal=novelty_signal,
            action_taken=action,
            position=self.agent_pos,
        )

    def encode_for_brain(self, n_input: int) -> torch.Tensor:
        """Encode the current visual field into the brain's sensory dimensionality."""
        vf = self.visual_field()
        if vf.numel() < n_input:
            return torch.cat([vf, torch.zeros(n_input - vf.numel(), device=self.device)])
        return vf[:n_input]

    def decode_action(self, prefrontal_output: torch.Tensor) -> int:
        """Decode the prefrontal cortex output into a gridworld action.

        Splits the output into 5 regions and picks the one with most activity.
        """
        p = prefrontal_output.flatten().float()
        if p.numel() < 5:
            return STAY
        chunk = p.numel() // 5
        scores = torch.tensor([
            p[i * chunk:(i + 1) * chunk].sum() for i in range(5)
        ])
        return int(scores.argmax())

    def render_ascii(self) -> str:
        """Render the world as an ASCII string."""
        lines = []
        for r in range(self.height):
            row = ""
            for c in range(self.width):
                if (r, c) == self.agent_pos:
                    row += "@"
                else:
                    row += CELL_NAMES.get(self.grid[r][c], ".")
            lines.append(row)
        return "\n".join(lines)

    def state_dict(self) -> dict:
        return {
            "grid": [row[:] for row in self.grid],
            "agent_pos": self.agent_pos,
            "step_count": self.step_count,
            "total_reward": self.total_reward,
            "total_pain": self.total_pain,
        }

    def load_state_dict(self, sd: dict) -> None:
        self.grid = sd["grid"]
        self.agent_pos = tuple(sd["agent_pos"])
        self.step_count = sd["step_count"]
        self.total_reward = sd["total_reward"]
        self.total_pain = sd["total_pain"]
