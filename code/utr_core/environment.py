"""Grid environment for aliased navigation experiments.

Provides a discrete grid world where each free cell emits an observation symbol.
Multiple cells may share the same symbol, creating perceptual aliasing that
requires sequential context to resolve.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

ACTIONS = ["U", "D", "L", "R"]
DIRS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


@dataclass
class GridEnv:
    """A discrete grid world with observation symbols per cell.

    Attributes
    ----------
    name : str
        Human-readable environment identifier.
    grid : List[str]
        Each string is a row; ``#`` denotes walls, other characters are
        observation symbols.
    """

    name: str
    grid: List[str]

    def __post_init__(self) -> None:
        self.H = len(self.grid)
        self.W = len(self.grid[0])
        self.free: List[Tuple[int, int]] = []
        self.obs_char: Dict[Tuple[int, int], str] = {}
        for r, row in enumerate(self.grid):
            assert len(row) == self.W, "All grid rows must have equal width."
            for c, ch in enumerate(row):
                if ch != "#":
                    self.free.append((r, c))
                    self.obs_char[(r, c)] = ch
        self.state_to_idx = {s: i for i, s in enumerate(self.free)}
        self.idx_to_state = {i: s for s, i in self.state_to_idx.items()}
        self.obs_symbols = sorted(set(self.obs_char.values()))
        self.obs_to_id = {o: i for i, o in enumerate(self.obs_symbols)}
        self.id_to_obs = {i: o for o, i in self.obs_to_id.items()}
        self.n_obs = len(self.obs_symbols)
        self.n_actions = len(ACTIONS)
        self.action_to_id = {a: i for i, a in enumerate(ACTIONS)}
        self.id_to_action = {i: a for a, i in self.action_to_id.items()}

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def observe(self, state: Tuple[int, int]) -> int:
        """Return observation id for a grid coordinate."""
        return self.obs_to_id[self.obs_char[state]]

    def step(
        self, state: Tuple[int, int], action: str
    ) -> Tuple[int, int]:
        """Apply action; return new state (wall collisions → no movement)."""
        dr, dc = DIRS[action]
        nxt = (state[0] + dr, state[1] + dc)
        return nxt if nxt in self.state_to_idx else state

    def random_walk(
        self, length: int, rng: random.Random
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate one random-walk trajectory.

        Returns
        -------
        obs : np.ndarray[int]  shape (length,)
        actions : np.ndarray[int]  shape (length-1,)
        states : np.ndarray[int]  shape (length,) — position indices
        """
        state = rng.choice(self.free)
        obs = [self.observe(state)]
        states = [self.state_to_idx[state]]
        actions = []
        for _ in range(length - 1):
            a = rng.choice(ACTIONS)
            state = self.step(state, a)
            actions.append(self.action_to_id[a])
            obs.append(self.observe(state))
            states.append(self.state_to_idx[state])
        return (
            np.asarray(obs, dtype=np.int64),
            np.asarray(actions, dtype=np.int64),
            np.asarray(states, dtype=np.int64),
        )

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def alias_stats(self) -> dict:
        """Return statistics about perceptual aliasing."""
        counts = Counter(self.obs_char.values())
        return {
            "n_positions": len(self.free),
            "n_obs_symbols": self.n_obs,
            "max_alias": max(counts.values()),
            "mean_alias": float(np.mean(list(counts.values()))),
            "alias_counts": dict(sorted(counts.items())),
        }

    def get_aliased_obs(self) -> set:
        """Return observation ids that appear in more than one position."""
        obs_to_states: Dict[int, set] = {}
        for state in self.free:
            o = self.observe(state)
            obs_to_states.setdefault(o, set()).add(self.state_to_idx[state])
        return {o for o, states in obs_to_states.items() if len(states) > 1}


# ------------------------------------------------------------------
# Built-in maze constructors
# ------------------------------------------------------------------


def make_open_aliased_grid(seed: int = 0) -> GridEnv:
    """8×10 open grid with randomly assigned observation symbols (8 symbols).

    Symbols are assigned with non-uniform probability so that alias counts vary
    naturally — some symbols appear many times, others only a few.  Each symbol
    is guaranteed at least one occurrence.
    """
    rng = np.random.default_rng(seed)
    H, W, n_obs = 8, 10, 8
    grid = np.full((H, W), "#", dtype="<U1")
    symbols = [chr(ord("A") + i) for i in range(n_obs)]
    free = []
    for r in range(1, H - 1):
        for c in range(1, W - 1):
            free.append((r, c))

    # Non-uniform symbol weights → natural alias variance
    weights = rng.uniform(0.5, 2.0, size=n_obs)
    weights /= weights.sum()
    assignments = rng.choice(symbols, size=len(free), replace=True, p=weights)

    # Guarantee every symbol appears at least once
    for i, sym in enumerate(symbols):
        assignments[i] = sym
    rng.shuffle(assignments)
    for state, sym in zip(free, assignments):
        grid[state] = sym
    return GridEnv("open_aliased_grid", ["".join(row) for row in grid])


def make_wall_aliased_maze(seed: int = 2) -> GridEnv:
    """8×10 wall maze with 40 free positions, 8 symbols, max alias ~8.

    Interior obstacles (9 cells) create a multi-chamber topology that forces
    detours, producing richer temporal context for CSCG clone differentiation.
    Observation symbols are randomly assigned to free cells; the wall layout
    is fixed.
    """
    rng = np.random.default_rng(seed)
    n_obs = 8
    symbols = [chr(ord("A") + i) for i in range(n_obs)]

    wall_template = [
        "##########",
        "#........#",
        "#..##..#.#",
        "#.#...#..#",
        "#..##....#",
        "#....#...#",
        "#........#",
        "##########",
    ]

    # Collect free positions from the template
    free = []
    grid = [list(row) for row in wall_template]
    for r in range(len(wall_template)):
        for c in range(len(wall_template[r])):
            if wall_template[r][c] == ".":
                free.append((r, c))

    # Non-uniform random assignment – ensure every symbol appears at least once
    weights = rng.uniform(0.5, 2.0, size=n_obs)
    weights /= weights.sum()
    assignments = rng.choice(symbols, size=len(free), replace=True, p=weights)
    for i, sym in enumerate(symbols):
        assignments[i] = sym
    rng.shuffle(assignments)
    for (r, c), sym in zip(free, assignments):
        grid[r][c] = sym

    return GridEnv("wall_aliased_maze", ["".join(row) for row in grid])


def make_two_corridor_maze() -> GridEnv:
    """Two visually identical corridors connected by unique side connectors.

    Tests whether clone states can distinguish topologically different
    locations that share observation symbols, using only transition context.
    """
    grid = [
        "##########",
        "#PABCDEFQ#",
        "#R######S#",
        "#PABCDEFQ#",
        "##########",
    ]
    return GridEnv("two_corridor_alias", grid)


# ------------------------------------------------------------------
# Data generation
# ------------------------------------------------------------------


def generate_dataset(
    env: GridEnv, n_seq: int, length: int, seed: int
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Generate *n_seq* random-walk trajectories of *length* steps."""
    rng = random.Random(seed)
    return [env.random_walk(length, rng) for _ in range(n_seq)]
