"""Exploration strategies for transfer experiments.

Provides a unified interface for action selection during online exploration
in a new environment. All strategies accept the same inputs and return
(action_id, diagnostic_dict).

Usage:
    from utr_core.exploration import RandomWalk, NoveltyExploration, InformationGainExploration
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from utr_core.metrics import normalize_vec

# Action string mapping (matches GridEnv.ACTIONS)
DIRS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
ACTIONS = ["U", "D", "L", "R"]


def _simulate_action(env: Any, state_pos: Tuple[int, int], action_id: int) -> Optional[Tuple[int, int]]:
    """Simulate taking action_id from state_pos, return next position or None."""
    a_str = ACTIONS[action_id] if action_id < len(ACTIONS) else ACTIONS[0]
    dr, dc = DIRS[a_str]
    nxt = (state_pos[0] + dr, state_pos[1] + dc)
    if nxt in getattr(env, "state_to_idx", {}):
        return nxt
    return None


class ExplorationStrategy(ABC):
    """Base class for exploration strategies."""

    @abstractmethod
    def select_action(
        self,
        env: Any,
        state: int,
        obs: int,
        belief: np.ndarray,
        visited_states: set,
        rng: np.random.Generator,
    ) -> Tuple[int, Dict]:
        """Select an action.

        Parameters
        ----------
        env : Any
            Environment with .free, .state_to_idx, .observe(), .step(), .n_actions
        state : int
            Current state index.
        obs : int
            Current observation id.
        belief : (K,) float
            Current belief over clones.
        visited_states : set of int
            Set of visited state indices.
        rng : np.random.Generator

        Returns
        -------
        action_id : int
        diagnostic : dict
        """
        ...


class RandomWalk(ExplorationStrategy):
    """Baseline 1: Uniform random action selection."""

    def select_action(
        self,
        env: Any,
        state: int,
        obs: int,
        belief: np.ndarray,
        visited_states: set,
        rng: np.random.Generator,
    ) -> Tuple[int, Dict]:
        n_actions = getattr(env, "n_actions", 4)
        action = int(rng.integers(n_actions))
        return action, {"strategy": "random_walk"}


class NoveltyExploration(ExplorationStrategy):
    """Novelty-driven exploration: prefer actions leading to unvisited states.

    For each action, simulate the outcome from all possible current positions
    (consistent with current observation) and compute the fraction that leads
    to unvisited states.
    """

    def select_action(
        self,
        env: Any,
        state: int,
        obs: int,
        belief: np.ndarray,
        visited_states: set,
        rng: np.random.Generator,
    ) -> Tuple[int, Dict]:
        n_actions = getattr(env, "n_actions", 4)
        scores = self._compute_novelty_scores(env, obs, visited_states, n_actions)

        # If all scores are zero (e.g., no valid moves), fall back to random
        if scores.max() < 1e-12:
            action = int(rng.integers(n_actions))
        else:
            # Sample proportional to novelty scores
            probs = scores / (scores.sum() + 1e-12)
            action = int(rng.choice(n_actions, p=probs))

        return action, {"strategy": "novelty", "novelty_scores": scores.tolist()}

    def _compute_novelty_scores(
        self, env: Any, obs: int, visited_states: set, n_actions: int
    ) -> np.ndarray:
        """Compute per-action novelty score."""
        scores = np.zeros(n_actions, dtype=float)

        free_positions = getattr(env, "free", [])
        for state_pos in free_positions:
            if env.observe(state_pos) != obs:
                continue

            for a_idx in range(n_actions):
                nxt = _simulate_action(env, state_pos, a_idx)
                if nxt is not None:
                    nxt_idx = env.state_to_idx[nxt]
                    if nxt_idx not in visited_states:
                        scores[a_idx] += 1.0

        # Normalize
        counts = np.zeros(n_actions, dtype=float)
        for state_pos in free_positions:
            if env.observe(state_pos) != obs:
                continue
            for a_idx in range(n_actions):
                nxt = _simulate_action(env, state_pos, a_idx)
                if nxt is not None:
                    counts[a_idx] += 1.0

        mask = counts > 0
        scores[mask] /= counts[mask]

        return scores


class InformationGainExploration(ExplorationStrategy):
    """Information-gain exploration: prefer actions that reduce belief entropy.

    For each action a, compute expected entropy of the posterior belief:
      E_{o'}[H(b_{t+1}^{a, o'})]
    Then select the action with minimum expected posterior entropy.

    If no CSCG model is available (model=None), falls back to novelty.
    """

    def __init__(self, model=None, alpha: float = 0.5):
        """
        Parameters
        ----------
        model : ActionClonedHMM, optional
            Trained CSCG model. Can be set/updated later via .update_model().
        alpha : float
            Weight for information gain vs novelty when both are available.
            Score = alpha * (1 - normalized_ig) + (1 - alpha) * novelty
        """
        self.model = model
        self.alpha = alpha
        self._novelty = NoveltyExploration()

    def update_model(self, model) -> None:
        """Update the CSCG model used for IG computation."""
        self.model = model

    def select_action(
        self,
        env: Any,
        state: int,
        obs: int,
        belief: np.ndarray,
        visited_states: set,
        rng: np.random.Generator,
    ) -> Tuple[int, Dict]:
        n_actions = getattr(env, "n_actions", 4)

        ig_scores = self._compute_ig_scores(obs, belief, n_actions)
        novelty_scores = self._novelty._compute_novelty_scores(
            env, obs, visited_states, n_actions
        )

        # Normalize IG to [0, 1]
        ig_min, ig_max = ig_scores.min(), ig_scores.max()
        ig_range = ig_max - ig_min
        if ig_range > 1e-12:
            ig_norm = (ig_scores - ig_min) / ig_range
        else:
            ig_norm = np.zeros(n_actions)

        # Combine: lower IG is better, so use (1 - ig_norm)
        combined = self.alpha * (1.0 - ig_norm) + (1.0 - self.alpha) * novelty_scores

        if combined.max() < 1e-12:
            action = int(rng.integers(n_actions))
        else:
            probs = combined / (combined.sum() + 1e-12)
            action = int(rng.choice(n_actions, p=probs))

        return action, {
            "strategy": "ig_novelty",
            "ig_scores": ig_scores.tolist(),
            "novelty_scores": novelty_scores.tolist(),
            "combined_scores": combined.tolist(),
        }

    def _compute_ig_scores(
        self, obs: int, belief: np.ndarray, n_actions: int
    ) -> np.ndarray:
        """Compute expected posterior entropy for each action.

        Returns
        -------
        ig_scores : (A,) float
            Lower is better (less entropy = more informative).
        """
        scores = np.zeros(n_actions, dtype=float)

        if self.model is None:
            return scores  # all zeros → fall back to novelty

        T = self.model.T  # (A, O, K, O', K')
        O, K = self.model.O, self.model.K

        for a in range(n_actions):
            expected_entropy = 0.0
            total_prob = 0.0

            for o_next in range(O):
                # Transition matrix for this (action, obs_cur, obs_next)
                M = T[a, obs, :, o_next, :]  # (K, K)
                # Predicted belief after observing o_next
                b_pred = belief @ M  # (K,)
                b_pred = normalize_vec(b_pred)

                # Probability of observing o_next under current belief
                p_obs = float(b_pred.sum())
                if p_obs < 1e-12:
                    continue

                # Entropy of predicted belief
                H = float(-np.sum(b_pred * np.log(np.clip(b_pred, 1e-12, 1.0))))
                expected_entropy += p_obs * H
                total_prob += p_obs

            if total_prob > 1e-12:
                scores[a] = expected_entropy / total_prob

        return scores


class CompositeExploration(ExplorationStrategy):
    """Combines base exploration with optional memory-based scoring.

    Used by baselines that add memory retrieval on top of IG+novelty.
    """

    def __init__(
        self,
        base: ExplorationStrategy,
        memory_scores: Optional[np.ndarray] = None,
        mem_weight: float = 0.0,
        lambda_mem: float = 1.0,
    ):
        """
        Parameters
        ----------
        base : ExplorationStrategy
            Base strategy (e.g., InformationGainExploration).
        memory_scores : (A,) float, optional
            Per-action scores from experience memory retrieval.
        mem_weight : float
            Confidence-gated memory weight in [0, 1].
        lambda_mem : float
            Scaling factor for memory scores.
        """
        self.base = base
        self.memory_scores = memory_scores
        self.mem_weight = mem_weight
        self.lambda_mem = lambda_mem

    def set_memory_scores(
        self, scores: Optional[np.ndarray], mem_weight: float = 0.0
    ) -> None:
        """Update memory scores and weight for this step."""
        self.memory_scores = scores
        self.mem_weight = mem_weight

    def select_action(
        self,
        env: Any,
        state: int,
        obs: int,
        belief: np.ndarray,
        visited_states: set,
        rng: np.random.Generator,
    ) -> Tuple[int, Dict]:
        n_actions = getattr(env, "n_actions", 4)

        # Get base action and diagnostic
        action, diagnostic = self.base.select_action(
            env, state, obs, belief, visited_states, rng
        )

        # Add memory contribution if available
        if self.memory_scores is not None and self.mem_weight > 1e-6:
            mem_contribution = self.lambda_mem * self.mem_weight * self.memory_scores
            diagnostic["mem_contribution"] = mem_contribution.tolist()

            # Re-score: build score vector from base diagnostic
            if "combined_scores" in diagnostic:
                base_scores = np.array(diagnostic["combined_scores"])
            elif "novelty_scores" in diagnostic:
                base_scores = np.array(diagnostic["novelty_scores"])
            else:
                base_scores = np.ones(n_actions) / n_actions

            total = base_scores + mem_contribution

            if total.max() > 1e-12:
                probs = total / (total.sum() + 1e-12)
                action = int(rng.choice(n_actions, p=probs))
                diagnostic["final_scores"] = total.tolist()
            diagnostic["action"] = action

        return action, diagnostic