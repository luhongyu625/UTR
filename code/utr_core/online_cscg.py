"""Online incremental CSCG training for transfer experiments.

In the transfer setting, the CSCG model for a new environment is not
trained upfront. Instead, it starts from random initialization and is
incrementally updated as exploration data accumulates.

Usage:
    online = OnlineCSCG(n_obs=8, n_actions=4, n_clones=16, seed=42)
    online.add_trajectory(obs, actions, states)
    online.retrain(n_iter=5)
    belief = online.forward_filter(obs_seq, action_seq)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from utr_core.cscg import ActionClonedHMM
from utr_core.metrics import normalize_vec


class OnlineCSCG:
    """Online incremental CSCG trainer.

    Manages a growing data buffer and periodically retrains the CSCG model.
    Supports visit count tracking, confidence computation, and incremental
    model quality monitoring.
    """

    def __init__(
        self,
        n_obs: int,
        n_actions: int,
        n_clones: int,
        seed: int = 0,
        min_trajectories_for_retrain: int = 10,
    ):
        """
        Parameters
        ----------
        n_obs, n_actions, n_clones : int
            CSCG model dimensions.
        seed : int
            Random seed for model initialization.
        min_trajectories_for_retrain : int
            Minimum number of trajectories before retraining is allowed.
        """
        self.model = ActionClonedHMM(n_obs, n_actions, n_clones, seed=seed)
        self.buffer: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.visit_counts = np.zeros((n_obs, n_clones), dtype=float)
        self.min_trajectories = min_trajectories_for_retrain

        # Model quality tracking
        self._best_loglik = -np.inf
        self._retrain_count = 0
        self._last_loglik = -np.inf

    @property
    def O(self) -> int:
        return self.model.O

    @property
    def K(self) -> int:
        return self.model.K

    @property
    def A(self) -> int:
        return self.model.A

    @property
    def n_trajectories(self) -> int:
        return len(self.buffer)

    def add_trajectory(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        states: Optional[np.ndarray] = None,
    ) -> None:
        """Add a trajectory to the buffer and update visit counts.

        Parameters
        ----------
        obs : (T,) int
        actions : (T,) int
        states : (T,) int, optional
            Ground-truth state indices for visit counting.
        """
        self.buffer.append((obs.copy(), actions.copy(),
                             states.copy() if states is not None else None))
        self._update_visit_counts(obs, actions, states)

    def add_buffer(self, trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]):
        """Add multiple trajectories at once."""
        for obs, actions, states in trajectories:
            self.add_trajectory(obs, actions, states)

    def _update_visit_counts(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        states: Optional[np.ndarray] = None,
    ) -> None:
        """Update clone visit counts using Viterbi decoding."""
        if len(obs) < 2:
            return

        try:
            clones = self.model.viterbi(obs, actions)  # (T,) int
            for t in range(len(obs)):
                k = int(clones[t])
                o = int(obs[t])
                self.visit_counts[o, k] += 1.0
        except Exception:
            # Viterbi may fail on very early/untrained model
            # Fall back to uniform distribution
            for t in range(len(obs)):
                o = int(obs[t])
                self.visit_counts[o, :] += 1.0 / self.K

    def retrain(
        self,
        n_iter: int = 5,
        require_improvement: bool = True,
    ) -> Dict[str, float]:
        """Retrain CSCG on all buffered data.

        Uses warm-start: EM continues from current model parameters.

        Parameters
        ----------
        n_iter : int
            Number of EM iterations for this retrain step.
        require_improvement : bool
            If True, reverts to previous model if loglik drops > 10%.

        Returns
        -------
        info : dict with 'loglik', 'improved', 'retrain_count'
        """
        if self.n_trajectories < self.min_trajectories:
            return {
                "loglik": -np.inf,
                "improved": False,
                "retrain_count": self._retrain_count,
                "skipped": True,
            }

        # Prepare sequences for fit()
        sequences = [(obs, actions) for obs, actions, _ in self.buffer]

        # Save current model state for rollback
        T_backup = self.model.T.copy()
        pi_backup = self.model.pi.copy()
        prev_loglik = self._last_loglik

        try:
            history = self.model.fit(sequences, n_iter=n_iter)
            new_loglik = history[-1] if history else -np.inf
        except Exception:
            # EM failed — restore backup
            self.model.T = T_backup
            self.model.pi = pi_backup
            return {
                "loglik": prev_loglik,
                "improved": False,
                "retrain_count": self._retrain_count,
                "skipped": False,
                "em_failed": True,
            }

        # Check for catastrophic regression
        if require_improvement and prev_loglik > -np.inf:
            if new_loglik < prev_loglik * 0.9:
                # More than 10% drop — rollback
                self.model.T = T_backup
                self.model.pi = pi_backup
                return {
                    "loglik": prev_loglik,
                    "improved": False,
                    "retrain_count": self._retrain_count,
                    "skipped": False,
                    "rolled_back": True,
                    "attempted_loglik": new_loglik,
                }

        self._last_loglik = new_loglik
        self._retrain_count += 1
        if new_loglik > self._best_loglik:
            self._best_loglik = new_loglik

        return {
            "loglik": new_loglik,
            "improved": new_loglik > prev_loglik,
            "retrain_count": self._retrain_count,
            "skipped": False,
        }

    def forward_filter(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
    ) -> np.ndarray:
        """Run CSCG forward filtering to get belief states.

        Parameters
        ----------
        obs : (T,) int
        actions : (T-1,) int

        Returns
        -------
        beliefs : (T, K) float
            Normalized belief at each time step.
        """
        T_len = len(obs)
        K = self.K
        beliefs = np.zeros((T_len, K), dtype=float)

        # Initial belief: use prior conditioned on first observation
        beliefs[0] = normalize_vec(self.model.pi[obs[0]])

        for t in range(T_len - 1):
            a = int(actions[t])
            o_cur = int(obs[t])
            o_next = int(obs[t + 1])

            # Predict: b_{t+1|t} = b_t @ T[a, o_cur, :, o_next, :]
            M = self.model.T[a, o_cur, :, o_next, :]  # (K, K)
            b_pred = beliefs[t] @ M  # (K,)

            # Update: normalize
            beliefs[t + 1] = normalize_vec(b_pred)

        return beliefs

    def get_sequences(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Return (obs, actions) pairs for all buffered trajectories."""
        return [(obs, actions) for obs, actions, _ in self.buffer]

    def get_trajectory_count(self) -> int:
        return len(self.buffer)

    def get_total_steps(self) -> int:
        return sum(len(obs) for obs, _, _ in self.buffer)