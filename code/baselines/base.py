"""Abstract base class for all comparison baselines.

Every baseline must implement the five core methods (fit / encode / transfer /
decode / evaluate) so it can be dropped into the UTR evaluation pipeline with
no changes to the experiment harness.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np


@dataclass
class BaselineResult:
    """Standardised container for baseline evaluation results."""

    method: str
    env_name: str
    D: int  # compression dimension
    metrics: Dict[str, float] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    # --- Convenience accessors ---
    @property
    def tv(self) -> float:
        return self.metrics.get("tv", float("nan"))

    @property
    def cosine(self) -> float:
        return self.metrics.get("cosine", float("nan"))

    @property
    def position_accuracy(self) -> float:
        return self.metrics.get("position_accuracy", float("nan"))

    @property
    def top1_agreement(self) -> float:
        return self.metrics.get("clone_top1_agreement", float("nan"))


class BaseBaseline(ABC):
    """Uniform interface for all comparison baselines.

    Implementing classes must provide:

    - ``fit(env, trajectories)`` — learn from data
    - ``encode(belief, obs) → h`` — compress
    - ``transfer(h, action) → h'`` — propagate
    - ``decode(h, obs) → belief`` — decompress
    - ``evaluate(test_trajectories) → BaselineResult`` — measure

    Each baseline has a ``name`` class attribute for reporting.
    """

    name: str = "base"

    def __init__(self, D: int = 64, seed: int = 0):
        self.D = D
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    @abstractmethod
    def fit(
        self,
        env: Any,
        trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> None:
        """Train the baseline on an environment and data."""
        ...

    @abstractmethod
    def encode(self, belief: np.ndarray, observation: int) -> np.ndarray:
        """Compress a belief vector into a state representation h ∈ R^D (or C^D).

        Parameters
        ----------
        belief : (K,) float
        observation : int

        Returns
        -------
        h : (D,) array (real or complex)
        """
        ...

    @abstractmethod
    def transfer(self, h: np.ndarray, action: int) -> np.ndarray:
        """Propagate state through one action step."""
        ...

    @abstractmethod
    def decode(self, h: np.ndarray, observation: int) -> np.ndarray:
        """Recover belief distribution from compressed state."""
        ...

    @abstractmethod
    def evaluate(
        self,
        test_trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        env: Any = None,
    ) -> BaselineResult:
        """Run full evaluation on test trajectories."""
        ...

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _reset_rng(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def __repr__(self) -> str:
        return f"{self.name}(D={self.D})"
