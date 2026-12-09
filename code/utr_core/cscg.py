"""Action-conditioned Cloned Hidden Markov Model (CSCG).

This is the foundational sequence-learning model from:
  George et al. (2021, 2024) "Space is a latent sequence."
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from utr_core.environment import GridEnv


class ActionClonedHMM:
    """Action-conditioned cloned HMM with deterministic observations.

    Hidden state at time *t* is the pair ``(observed_symbol o_t, clone k)``.
    The transition tensor is::

        P(o_{t+1}, clone_{t+1} | o_t, clone_t, action_t)
        shape = (A, O, K, O, K)

    Parameters
    ----------
    n_obs : int
        Number of observation symbols.
    n_actions : int
        Number of discrete actions.
    n_clones : int
        Number of clones per observation symbol.
    pseudocount : float
        Dirichlet smoothing for EM.
    seed : int
        Random seed for parameter initialisation.
    """

    def __init__(
        self,
        n_obs: int,
        n_actions: int,
        n_clones: int,
        pseudocount: float = 1e-4,
        seed: int = 0,
    ):
        self.O = n_obs
        self.A = n_actions
        self.K = n_clones
        self.pseudocount = pseudocount
        rng = np.random.default_rng(seed)
        self.T = rng.gamma(1.0, 1.0, size=(self.A, self.O, self.K, self.O, self.K))
        self.T /= self.T.sum(axis=(3, 4), keepdims=True)
        self.pi = np.ones((self.O, self.K), dtype=float) / self.K

    # ------------------------------------------------------------------
    # E-step
    # ------------------------------------------------------------------

    def e_step_sequence(
        self, obs: np.ndarray, actions: np.ndarray
    ) -> Tuple[np.ndarray, List[np.ndarray], float]:
        """Baum-Welch forward-backward for a single sequence.

        Returns
        -------
        gamma : (T, K)  — posterior over clones at each step
        xis : list of (K, K)  — pairwise posteriors for t→t+1
        loglik : float  — sequence log-likelihood
        """
        T_len = len(obs)
        K = self.K
        alpha = np.zeros((T_len, K), dtype=float)
        scales = np.ones(T_len, dtype=float)
        alpha[0] = self.pi[obs[0]]
        s0 = alpha[0].sum()
        alpha[0] = alpha[0] / s0 if s0 > 0 else np.ones(K) / K
        scales[0] = max(s0, 1e-300)

        for t in range(T_len - 1):
            M = self.T[actions[t], obs[t], :, obs[t + 1], :]
            nxt = alpha[t] @ M
            s = nxt.sum()
            if s <= 0 or not np.isfinite(s):
                alpha[t + 1] = np.ones(K) / K
                scales[t + 1] = 1e-300
            else:
                alpha[t + 1] = nxt / s
                scales[t + 1] = max(s, 1e-300)

        beta = np.ones((T_len, K), dtype=float)
        for t in range(T_len - 2, -1, -1):
            M = self.T[actions[t], obs[t], :, obs[t + 1], :]
            beta[t] = (M @ beta[t + 1]) / scales[t + 1]

        gamma = alpha * beta
        gamma_sum = gamma.sum(axis=1, keepdims=True)
        gamma = np.divide(
            gamma, gamma_sum, out=np.ones_like(gamma) / K, where=gamma_sum > 0
        )

        xis = []
        for t in range(T_len - 1):
            M = self.T[actions[t], obs[t], :, obs[t + 1], :]
            xi = alpha[t][:, None] * M * beta[t + 1][None, :]
            s = xi.sum()
            if s <= 0 or not np.isfinite(s):
                xi = np.ones((K, K), dtype=float) / (K * K)
            else:
                xi = xi / s
            xis.append(xi)

        loglik = float(np.sum(np.log(scales)))
        return gamma, xis, loglik

    # ------------------------------------------------------------------
    # M-step / training
    # ------------------------------------------------------------------

    def fit(
        self,
        sequences: List[Tuple[np.ndarray, np.ndarray]],
        n_iter: int = 40,
    ) -> List[float]:
        """Train via EM.

        Parameters
        ----------
        sequences : list of (obs, actions) tuples
        n_iter : number of EM iterations

        Returns
        -------
        history : per-iteration log-likelihood
        """
        history = []
        for _ in range(n_iter):
            counts = np.full_like(self.T, self.pseudocount)
            pi_counts = np.full_like(self.pi, self.pseudocount)
            loglik = 0.0
            for obs, actions in sequences:
                gamma, xis, ll = self.e_step_sequence(obs, actions)
                loglik += ll
                pi_counts[obs[0]] += gamma[0]
                for t, xi in enumerate(xis):
                    counts[actions[t], obs[t], :, obs[t + 1], :] += xi
            self.T = counts / counts.sum(axis=(3, 4), keepdims=True)
            self.pi = pi_counts / pi_counts.sum(axis=1, keepdims=True)
            history.append(loglik)
        return history

    # ------------------------------------------------------------------
    # Decoding
    # ------------------------------------------------------------------

    def viterbi(self, obs: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Viterbi decoding — most probable clone sequence."""
        T_len = len(obs)
        K = self.K
        log_T = np.log(np.maximum(self.T, 1e-300))
        log_pi = np.log(np.maximum(self.pi, 1e-300))
        dp = np.zeros((T_len, K), dtype=float)
        back = np.zeros((T_len, K), dtype=np.int64)
        dp[0] = log_pi[obs[0]]
        for t in range(T_len - 1):
            M = log_T[actions[t], obs[t], :, obs[t + 1], :]
            scores = dp[t][:, None] + M
            back[t + 1] = np.argmax(scores, axis=0)
            dp[t + 1] = np.max(scores, axis=0)
            dp[t + 1] -= np.max(dp[t + 1])
        path = np.zeros(T_len, dtype=np.int64)
        path[-1] = int(np.argmax(dp[-1]))
        for t in range(T_len - 1, 0, -1):
            path[t - 1] = back[t, path[t]]
        return path

    def sequence_loglik(self, obs: np.ndarray, actions: np.ndarray) -> float:
        """Log-likelihood of a single sequence under the current model."""
        _, _, ll = self.e_step_sequence(obs, actions)
        return ll


# ------------------------------------------------------------------
# Clone ↔ position mapping
# ------------------------------------------------------------------


def clone_position_map(
    model: ActionClonedHMM,
    train_data: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Dict[Tuple[int, int], int]:
    """Map each (obs, clone) pair to its most frequent true grid position.

    This is a post-hoc assignment used for evaluation only — the CSCG does
    *not* have access to position labels during training.
    """
    counts: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
    obs_state_counts: Dict[int, Counter] = defaultdict(Counter)
    for obs, actions, states in train_data:
        path = model.viterbi(obs, actions)
        for o, k, st in zip(obs, path, states):
            counts[(int(o), int(k))][int(st)] += 1
            obs_state_counts[int(o)][int(st)] += 1
    mapping = {}
    for o in range(model.O):
        default_state = obs_state_counts[o].most_common(1)[0][0]
        for k in range(model.K):
            mapping[(o, k)] = (
                counts[(o, k)].most_common(1)[0][0]
                if counts[(o, k)]
                else default_state
            )
    return mapping


# ------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------


def evaluate_cscg(
    model: ActionClonedHMM,
    data: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    mapping: Dict[Tuple[int, int], int],
    env: GridEnv,
) -> dict:
    """Evaluate CSCG position accuracy, with alias-aware breakdown."""
    obs_to_states: Dict[int, set] = defaultdict(set)
    for s in env.free:
        obs_to_states[env.observe(s)].add(env.state_to_idx[s])
    aliased_obs = {o for o, states in obs_to_states.items() if len(states) > 1}

    total = correct = alias_total = alias_correct = 0
    ll = 0.0
    n_steps = 0
    for obs, actions, states in data:
        path = model.viterbi(obs, actions)
        ll += model.sequence_loglik(obs, actions)
        n_steps += len(obs)
        for o, k, st in zip(obs, path, states):
            pred = mapping[(int(o), int(k))]
            total += 1
            correct += int(pred == int(st))
            if int(o) in aliased_obs:
                alias_total += 1
                alias_correct += int(pred == int(st))
    return {
        "position_accuracy": correct / total if total else 0.0,
        "alias_position_accuracy": (
            alias_correct / alias_total if alias_total else float("nan")
        ),
        "loglik_per_step": ll / n_steps if n_steps else float("nan"),
    }


# ------------------------------------------------------------------
# Training harness
# ------------------------------------------------------------------


def train_cscg_model(
    env: GridEnv,
    train_n: int,
    test_n: int,
    length: int,
    n_iter: int,
    restarts: int,
    seed: int = 7,
    seed_offset: int = 0,
    clone_override: Optional[int] = None,
) -> Tuple[
    ActionClonedHMM,
    Dict[Tuple[int, int], int],
    List,
    List,
    List[float],
    int,
]:
    """Train a CSCG on *env* and return model + mapping + data + history.

    Parameters
    ----------
    clone_override : int, optional
        If given, use this many clones per observation instead of the
        environment's max alias.
    """
    from utr_core.environment import generate_dataset

    train_data = generate_dataset(env, train_n, length, seed + seed_offset)
    test_data = generate_dataset(
        env, test_n, length, seed + 10_000 + seed_offset
    )
    train_sequences = [(obs, actions) for obs, actions, _ in train_data]
    K = (
        clone_override
        if clone_override is not None
        else int(env.alias_stats()["max_alias"])
    )

    best = None
    for r in range(restarts):
        model = ActionClonedHMM(
            env.n_obs, env.n_actions, K, seed=seed + seed_offset + 31 * r
        )
        hist = model.fit(train_sequences, n_iter=n_iter)
        if best is None or hist[-1] > best[0]:
            best = (hist[-1], model, hist, r)
    assert best is not None
    _, model, history, best_restart = best
    mapping = clone_position_map(model, train_data)
    return model, mapping, train_data, test_data, history, best_restart
