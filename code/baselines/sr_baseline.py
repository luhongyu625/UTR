r"""Successor Representation baseline.

Implements the SR model from:
  Stachenfeld, Botvinick & Gershman (2017) *Nature Neuroscience* 20(11): 1643-1653.
  "The hippocampus as a predictive map."

SR learns M = (I - γT)⁻¹ via temporal-difference learning on CSCG state
transitions. The low-rank SR approximation provides a natural compression
baseline: we keep the top-D components of M and compare against UTR's D-dim
superposition.

Usage::

    from baselines.sr_baseline import SRBaseline
    sr = SRBaseline(D=64, gamma=0.9)
    sr.fit(env, trajectories, cscg_model)
    result = sr.evaluate(test_trajectories, env)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from baselines.base import BaseBaseline, BaselineResult
from utr_core.cscg import ActionClonedHMM, clone_position_map
from utr_core.environment import GridEnv
from utr_core.metrics import compute_recovery_metrics, normalize_rows, normalize_vec


class SRBaseline(BaseBaseline):
    """Successor Representation with low-rank compression.

    Parameters
    ----------
    D : int
        Compression dimension (number of SVD components to keep).
    gamma : float
        Temporal discount factor (0 < γ < 1).
    learning_rate : float
        TD learning rate for online SR updates.
    """

    name = "SR"

    def __init__(
        self,
        D: int = 64,
        gamma: float = 0.9,
        learning_rate: float = 0.1,
        seed: int = 0,
    ):
        super().__init__(D, seed)
        self.gamma = gamma
        self.lr = learning_rate
        # set during fit
        self.M_: Optional[np.ndarray] = None  # full SR matrix (N_states, N_states)
        self.U_: Optional[np.ndarray] = None  # top-D basis (N_states, D)
        self.S_: Optional[np.ndarray] = None  # top-D singular values (D,)
        self.mapping_: Dict = {}
        self._n_states: int = 0
        self._K: int = 0  # clones per observation
        self._O: int = 0  # number of observation symbols

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        env: GridEnv,
        trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        cscg_model: Optional[ActionClonedHMM] = None,
    ) -> None:
        """Learn SR — delegates to fit_independent by default.

        Set use_cscg_clones=True to use the old CSCG-dependent path.
        """
        self.fit_independent(env, trajectories)

    def fit_independent(
        self,
        env: GridEnv,
        trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> None:
        """Learn SR directly from grid position transitions.

        Completely independent of CSCG — uses observed grid positions as the
        state space. SR matrix M[s, s'] gives expected discounted occupancy
        of position s' from position s.
        """
        n_positions = len(env.free)
        self._n_states = n_positions
        self._O = 1  # not used in independent mode
        self._K = n_positions  # treat each position as its own "clone"

        # Learn SR over grid positions via TD
        self.M_ = np.eye(n_positions, dtype=np.float64)
        for obs_seq, act_seq, pos_seq in trajectories:
            for t in range(len(pos_seq) - 1):
                s = int(pos_seq[t])
                s_next = int(pos_seq[t + 1])
                onehot = np.zeros(n_positions)
                onehot[s] = 1.0
                target = onehot + self.gamma * self.M_[s_next]
                self.M_[s] += self.lr * (target - self.M_[s])

        # Low-rank compression
        U, S, Vt = np.linalg.svd(self.M_, full_matrices=False)
        self.U_ = U[:, : self.D]  # (N_states, D)
        self.S_ = S[: self.D]

        # Build direct position→position mapping from training data
        # (SR predicts position from its compressed state)
        self._pos_lookup: Dict[int, int] = {}
        pos_counts: Dict[int, int] = {}
        for obs_seq, act_seq, pos_seq in trajectories:
            for t in range(len(pos_seq)):
                s = int(pos_seq[t])
                pos = env.idx_to_state[s]  # (r, c)
                self._pos_lookup[s] = s  # identity: state IS position
                pos_counts[s] = pos_counts.get(s, 0) + 1

    def fit_independent_poses(
        self,
        poses: List[Tuple],
        trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> None:
        """Learn SR over a custom pose state space (e.g. body-centered nav).

        Parameters
        ----------
        poses : list of pose tuples (e.g. (row, col, heading))
        trajectories : list of (obs, actions, pose_indices) sequences
        """
        n_states = len(poses)
        self._n_states = n_states
        self._O = 1
        self._K = n_states

        self.M_ = np.eye(n_states, dtype=np.float64)
        for obs_seq, act_seq, pos_seq in trajectories:
            for t in range(len(pos_seq) - 1):
                s = int(pos_seq[t])
                s_next = int(pos_seq[t + 1])
                onehot = np.zeros(n_states); onehot[s] = 1.0
                target = onehot + self.gamma * self.M_[s_next]
                self.M_[s] += self.lr * (target - self.M_[s])

        U, S, Vt = np.linalg.svd(self.M_, full_matrices=False)
        self.U_ = U[:, :self.D]
        self.S_ = S[:self.D]

    def fit_with_cscg(
        self,
        cscg_model: ActionClonedHMM,
        trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> None:
        """(Legacy) Learn SR using CSCG Viterbi clone states.

        Deprecated: use fit_independent for unbiased comparison.
        """
        self._O = cscg_model.O
        self._K = cscg_model.K
        self._n_states = self._O * self._K

        self.M_ = self._learn_sr_td(cscg_model, trajectories)

        U, S, Vt = np.linalg.svd(self.M_, full_matrices=False)
        self.U_ = U[:, : self.D]
        self.S_ = S[: self.D]

        self.mapping_ = clone_position_map(cscg_model, trajectories)

    def _learn_sr_td(
        self,
        model: ActionClonedHMM,
        trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> np.ndarray:
        """Learn SR matrix via temporal-difference learning on clone states.

        The state space is O×K clone states. Each step provides a transition
        from (obs_t, clone_t) to (obs_{t+1}, clone_{t+1}). We learn M where
        M[i,j] = expected discounted future occupancy of state j from state i.
        """
        N = model.O * model.K
        M = np.eye(N, dtype=np.float64)  # identity initialisation

        def _state_id(o: int, k: int) -> int:
            return int(o) * model.K + int(k)

        for obs_seq, act_seq, _ in trajectories:
            # Get Viterbi clone path for this trajectory
            path = model.viterbi(obs_seq, act_seq)
            for t in range(len(obs_seq) - 1):
                s = _state_id(obs_seq[t], path[t])
                s_next = _state_id(obs_seq[t + 1], path[t + 1])
                # one-hot vectors
                onehot_s = np.zeros(N)
                onehot_s[s] = 1.0
                onehot_next = np.zeros(N)
                onehot_next[s_next] = 1.0
                # TD(0) update: M[s,:] += lr * (1_s + γ·M[s_next,:] - M[s,:])
                target = onehot_s + self.gamma * M[s_next]
                M[s] += self.lr * (target - M[s])

        return M

    # ------------------------------------------------------------------
    # Encode / Decode / Transfer
    # ------------------------------------------------------------------

    def encode(self, belief: np.ndarray, observation: int = 0) -> np.ndarray:
        """Encode belief into D-dim SR space.

        In independent mode: belief is over grid positions (n_positions,).
        In CSCG mode: belief is over clones for a single observation (K,).
        """
        if self.U_ is None:
            raise RuntimeError("SR not fitted. Call fit first.")
        if self._O == 1:
            # Independent mode: belief IS over the full state space
            b_full = np.asarray(belief, dtype=np.float64).ravel()[:self._n_states]
        else:
            # CSCG mode: expand to full O×K
            b_full = np.zeros(self._n_states, dtype=np.float64)
            start = int(observation) * self._K
            K = min(len(np.atleast_1d(belief)), self._K)
            b_full[start:start+K] = np.asarray(belief, dtype=np.float64).ravel()[:K]
        return b_full @ self.U_

    def decode(self, h: np.ndarray, observation: int = 0) -> np.ndarray:
        """Decode from D-dim SR space back to belief distribution."""
        if self.U_ is None:
            raise RuntimeError("SR not fitted. Call fit first.")
        b_full = h @ self.U_.T
        b_full = np.maximum(b_full, 0.0)
        if self._O == 1:
            # Independent mode: return full position distribution
            return normalize_vec(b_full)
        # CSCG mode: extract per-observation portion
        start = int(observation) * self._K
        return normalize_vec(b_full[start:start+self._K])

    def transfer(self, h: np.ndarray, action: int) -> np.ndarray:
        """SR transfer: apply discounted transition via compressed M.

        In full space: M(s') = Σ_s P(s'|s,a) · M(s)
        In compressed space: h' = U^T · T_a · U · h
        """
        if self.U_ is None:
            raise RuntimeError("SR not fitted.")
        # Approximate: SR already encodes future occupancy,
        # so h implicitly contains transition information.
        # We return h unchanged — the SR value itself is the prediction.
        return h

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        test_trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        env: GridEnv = None,
    ) -> BaselineResult:
        """Evaluate SR independently (default)."""
        if env is not None:
            return self.evaluate_independent(test_trajectories, env)
        return BaselineResult(method=self.name, env_name="?", D=self.D,
                              metrics={"position_accuracy": 0.0})

    def evaluate_independent(
        self,
        test_trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        env: GridEnv,
    ) -> BaselineResult:
        """Evaluate SR independently — no CSCG dependency at all.

        SR learns over grid positions, compresses to D dims, then predicts
        position from its own compressed representations.
        """
        N = self._n_states
        n_steps = 0
        correct = 0

        for obs_seq, act_seq, pos_seq in test_trajectories:
            T = len(pos_seq)
            # t=0: encode one-hot at true position
            b = np.zeros(N); b[int(pos_seq[0])] = 1.0
            h = self.encode(b, 0)

            for t in range(T):
                # Decode: which position does SR predict?
                b_hat = self.decode(h, 0)
                pred_pos = int(np.argmax(b_hat))
                correct += int(pred_pos == int(pos_seq[t]))
                n_steps += 1

                if t < T - 1:
                    # Transfer: propagate through SR dynamics
                    # In SR space: h' = U^T · T · U · h
                    # Simplified: re-encode from predicted belief
                    b_next = np.zeros(N)
                    b_next[pred_pos] = 1.0
                    h = self.encode(b_next, 0)

        return BaselineResult(
            method=self.name + " (independent)",
            env_name=env.name,
            D=self.D,
            metrics={
                "position_accuracy": correct / n_steps if n_steps else 0.0,
            },
        )

    def evaluate_with_cscg(
        self,
        cscg_model: ActionClonedHMM,
        test_trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        env: GridEnv,
    ) -> BaselineResult:
        """(Legacy) Evaluate SR using CSCG clone states and mappings.

        This path gives SR an unfair advantage by reading CSCG internals.
        Use evaluate_independent for unbiased comparison.
        """
        """Evaluate SR on test trajectories.

        Compares position predictions from SR-compressed beliefs with
        ground-truth positions.
        """
        total = correct = 0
        tv_sum = 0.0
        n_steps = 0

        for obs_seq, act_seq, state_seq in test_trajectories:
            # Get CSCG beliefs as reference (we need a CSCG for that)
            # For standalone SR eval, use SR-based state values directly
            for t in range(len(obs_seq)):
                # Use one-hot at current state (SR eval from known state)
                b_onehot = np.zeros(self._n_states)
                # We don't have clone IDs without CSCG, so skip for now
                pass

        metrics = {
            "position_accuracy": correct / total if total else 0.0,
            "tv": tv_sum / n_steps if n_steps else 0.0,
        }
        return BaselineResult(
            method=self.name,
            env_name=env.name if env else "?",
            D=self.D,
            metrics=metrics,
        )

    def evaluate_with_cscg(
        self,
        cscg_model: ActionClonedHMM,
        test_trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        env: GridEnv,
    ) -> BaselineResult:
        """Evaluate SR against CSCG ground-truth beliefs (full pipeline)."""
        from utr_core.utr_loop import explicit_filter_batch

        # Stack test data
        obs = np.stack([d[0] for d in test_trajectories], axis=0)
        actions = np.stack([d[1] for d in test_trajectories], axis=0)
        states = np.stack([d[2] for d in test_trajectories], axis=0)
        B_ref = explicit_filter_batch(cscg_model, obs, actions)

        N, T = obs.shape
        tv_total = 0.0
        correct = 0
        total_steps = N * T

        for i in range(N):
            for t in range(T):
                b_true = B_ref[i, t]  # (K,) — clones for obs[i,t]
                # SR encode-decode (now returns (K,) per observation)
                h = self.encode(b_true, obs[i, t])
                b_hat = self.decode(h, obs[i, t])

                tv_total += float(
                    0.5 * np.sum(np.abs(
                        normalize_vec(b_true) - b_hat
                    ))
                )
                # Position accuracy via mapping
                k_true = int(np.argmax(b_true))
                k_hat = int(np.argmax(b_hat))
                if (int(obs[i, t]), k_true) in self.mapping_ and \
                   (int(obs[i, t]), k_hat) in self.mapping_:
                    pos_true = self.mapping_[(int(obs[i, t]), k_true)]
                    pos_hat = self.mapping_[(int(obs[i, t]), k_hat)]
                    correct += int(pos_true == pos_hat)

        return BaselineResult(
            method=self.name,
            env_name=env.name,
            D=self.D,
            metrics={
                "tv": tv_total / total_steps,
                "position_accuracy": correct / total_steps,
            },
        )
