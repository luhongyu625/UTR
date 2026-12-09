"""Transfer experiment loop: codebook abstraction + online exploration.

This module provides:
1. CodebookAdapter protocol — unified encode/decode interface for both
   RFF (complex) and MSR-Mem (real) codebooks.
2. RFFCodebookAdapter — wraps existing RFF codebook functions.
3. MSRMemCodebookAdapter — wraps MSRMemCodebook for cross-env retrieval.
4. run_transfer_experiment — the main online exploration-learning loop.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utr_core.cscg import ActionClonedHMM
from utr_core.exploration import (
    CompositeExploration,
    ExplorationStrategy,
    InformationGainExploration,
    RandomWalk,
)
from utr_core.metrics import normalize_rows, normalize_vec
from utr_core.msr_mem import (
    ExperienceMemory,
    MSRMemCodebook,
    MSRMemSystem,
    StructuralConfidence,
    StructuralFingerprint,
    compute_structural_fingerprint,
)
from utr_core.online_cscg import OnlineCSCG


# ═══════════════════════════════════════════════════════════════════
# 1. Codebook Adapter Protocol
# ═══════════════════════════════════════════════════════════════════


class CodebookAdapter(ABC):
    """Unified interface for different codebook types."""

    @abstractmethod
    def encode(self, obs_id: int, belief: np.ndarray) -> np.ndarray:
        """Encode belief into D-dim vector.

        Parameters
        ----------
        obs_id : int
        belief : (K,) float

        Returns
        -------
        h : (D,) — complex or real
        """
        ...

    @abstractmethod
    def decode(self, obs_id: int, h: np.ndarray) -> np.ndarray:
        """Decode D-dim vector back to belief.

        Parameters
        ----------
        obs_id : int
        h : (D,)

        Returns
        -------
        belief : (K,) float
        """
        ...

    @abstractmethod
    def supports_cross_env_retrieval(self) -> bool:
        """Whether this codebook provides cross-env retrieval vectors."""
        return False

    def get_retrieval_vector(
        self,
        obs_id: int,
        belief: np.ndarray,
        confidence: Optional[StructuralConfidence] = None,
        use_kappa: bool = True,
    ) -> Optional[np.ndarray]:
        """Get D-dim vector for cross-environment memory retrieval.

        Returns None if cross-env retrieval is not supported.
        """
        return None


class RFFCodebookAdapter(CodebookAdapter):
    """Wraps RFF codebook (complex, per-environment, no cross-env retrieval)."""

    def __init__(
        self,
        phi: np.ndarray,
        ridge_ops: np.ndarray,
        decoder: str = "gram_ridge",
    ):
        self.phi = phi  # (O, K, D) complex
        self.ridge_ops = ridge_ops  # (O, K, K)
        self.decoder = decoder
        self.D = phi.shape[2]

    def encode(self, obs_id: int, belief: np.ndarray) -> np.ndarray:
        # h = b @ phi[obs_id] → (D,) complex
        return belief @ self.phi[obs_id]

    def decode(self, obs_id: int, h: np.ndarray) -> np.ndarray:
        scores = h @ np.conjugate(self.phi[obs_id]).T
        if self.decoder == "gram_ridge":
            raw = scores @ self.ridge_ops[obs_id].T
        else:
            raw = scores
        return normalize_vec(raw)

    def supports_cross_env_retrieval(self) -> bool:
        return False

    def get_retrieval_vector(
        self,
        obs_id: int,
        belief: np.ndarray,
        confidence: Optional[StructuralConfidence] = None,
        use_kappa: bool = True,
    ) -> Optional[np.ndarray]:
        # For baseline 4: use real part of h_t as retrieval vector
        h = self.encode(obs_id, belief)
        return np.real(h)


class MSRMemCodebookAdapter(CodebookAdapter):
    """Wraps MSRMemCodebook (real, cross-env structured retrieval)."""

    def __init__(
        self,
        codebook: MSRMemCodebook,
        confidence: StructuralConfidence,
        disable_kappa: bool = False,
    ):
        self.codebook = codebook
        self.confidence = confidence
        self.disable_kappa = disable_kappa
        self.D = codebook.c.shape[2]

    def encode(self, obs_id: int, belief: np.ndarray) -> np.ndarray:
        return self.codebook.encode_h(belief, obs_id)

    def decode(self, obs_id: int, h: np.ndarray) -> np.ndarray:
        # MSR-Mem codebook is not designed for accurate unbind.
        # Use least-squares decode as diagnostic.
        c_obs = self.codebook.c[obs_id]  # (K, D)
        # b_hat = argmin ||h - c @ b||^2  →  b = (c^T c)^{-1} c^T h
        CtC = c_obs.T @ c_obs  # (D, D)
        try:
            CtC_inv = np.linalg.inv(CtC + 1e-6 * np.eye(self.D))
            b_hat = CtC_inv @ c_obs.T @ h
            return normalize_vec(b_hat)
        except np.linalg.LinAlgError:
            return normalize_vec(c_obs @ h)

    def supports_cross_env_retrieval(self) -> bool:
        return True

    def get_retrieval_vector(
        self,
        obs_id: int,
        belief: np.ndarray,
        confidence: Optional[StructuralConfidence] = None,
        use_kappa: bool = True,
    ) -> np.ndarray:
        conf = confidence if confidence is not None else self.confidence
        if self.disable_kappa or not use_kappa:
            # Force kappa = 1 → unweighted structural role average
            u_obs = self.codebook.u[obs_id]  # (K, D)
            return normalize_vec(belief @ u_obs)

        return self.codebook.encode_g(belief, obs_id, conf)


class RhoDirectAdapter(CodebookAdapter):
    """Baseline 5: direct rho_z retrieval without UTR compression.

    Not a real codebook — just provides retrieval vectors.
    """

    def __init__(self, fingerprint: StructuralFingerprint):
        self.fingerprint = fingerprint
        self.D = fingerprint.F  # retrieval dim = fingerprint dim

    def encode(self, obs_id: int, belief: np.ndarray) -> np.ndarray:
        return belief @ self.fingerprint.rho[obs_id]

    def decode(self, obs_id: int, h: np.ndarray) -> np.ndarray:
        # Not meaningful for this adapter
        K = self.fingerprint.K
        return np.ones(K) / K

    def supports_cross_env_retrieval(self) -> bool:
        return True

    def get_retrieval_vector(
        self,
        obs_id: int,
        belief: np.ndarray,
        confidence: Optional[StructuralConfidence] = None,
        use_kappa: bool = True,
    ) -> np.ndarray:
        return self.encode(obs_id, belief)


# ═══════════════════════════════════════════════════════════════════
# 2. Transfer Configuration
# ═══════════════════════════════════════════════════════════════════


@dataclass
class TransferConfig:
    """Configuration for a transfer experiment run."""

    # Exploration budget
    total_steps: int = 5000
    trajectory_length: int = 80

    # Online CSCG retraining
    cscg_retrain_interval: int = 500
    cscg_retrain_iters: int = 5

    # Fingerprint / confidence update
    fingerprint_update_interval: int = 500

    # Evaluation
    eval_interval: int = 50

    # MSR-Mem parameters
    D: int = 64
    beta: float = 1.0
    gamma_param: float = 0.3
    top_k_retrieval: int = 20

    # Exploration scoring weights
    lambda_ig: float = 1.0
    lambda_novelty: float = 0.5
    lambda_mem: float = 1.0

    # Stage controller
    use_stage_controller: bool = True
    low_threshold_control: bool = False


@dataclass
class TransferResult:
    """Results from a single transfer experiment run."""

    timecourse: pd.DataFrame  # per-eval-step metrics
    summary: Dict[str, float]
    diagnostics: Dict[str, Any] = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════
# 3. Unified trajectory generation
# ═══════════════════════════════════════════════════════════════════


def generate_trajectories(
    env: Any,
    n: int,
    length: int,
    rng: np.random.Generator,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Generate random walk trajectories, supporting GridEnv and SimpleGridEnv.

    Returns list of (obs, actions, states) tuples.
    """
    n_actions = env.n_actions
    actions_list = ["U", "D", "L", "R"][:n_actions]
    dir_map = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}

    trajectories = []
    free_list = list(getattr(env, "free", []))
    if not free_list:
        return trajectories

    for _ in range(n):
        start_pos = free_list[rng.integers(len(free_list))]
        state = env.state_to_idx[start_pos]

        obs_seq = np.zeros(length, dtype=int)
        act_seq = np.zeros(length - 1, dtype=int)
        state_seq = np.zeros(length, dtype=int)

        obs_seq[0] = env.observe(start_pos)
        state_seq[0] = state

        for t in range(length - 1):
            a_str = actions_list[int(rng.integers(n_actions))]
            act_seq[t] = env.action_to_id.get(a_str, int(rng.integers(n_actions)))
            dr, dc = dir_map[a_str]
            nxt = (start_pos[0] + dr, start_pos[1] + dc)
            if nxt in env.state_to_idx:
                start_pos = nxt
                state = env.state_to_idx[nxt]
            # else: stay in place (wall collision)

            obs_seq[t + 1] = env.observe(start_pos)
            state_seq[t + 1] = state

        trajectories.append((obs_seq, act_seq, state_seq))

    return trajectories


# ═══════════════════════════════════════════════════════════════════
# 4. Main Transfer Experiment Loop
# ═══════════════════════════════════════════════════════════════════


def run_transfer_experiment(
    # New environment
    new_env: Any,
    n_clones: int,
    # Codebook (None = no codebook, pure CSCG exploration)
    codebook: Optional[CodebookAdapter] = None,
    # Experience memory (None = no memory retrieval)
    memory: Optional[ExperienceMemory] = None,
    # Exploration strategy (None = random walk)
    exploration: Optional[ExplorationStrategy] = None,
    # MSR-Mem system (for stage controller and fingerprint updates)
    msr_system: Optional[MSRMemSystem] = None,
    # Whether this baseline uses the full 3-stage controller
    use_stage_controller: bool = False,
    low_threshold_control: bool = False,
    # Config
    config: Optional[TransferConfig] = None,
    seed: int = 42,
) -> TransferResult:
    """Run online exploration-learning loop in a new environment.

    Parameters
    ----------
    new_env : Any
        Environment with .free, .state_to_idx, .observe(), .step(),
        .n_obs, .n_actions, .action_to_id interfaces.
    n_clones : int
        Number of clones for CSCG in the new environment.
    codebook : CodebookAdapter, optional
        If None, no UTR encoding is used (pure CSCG baseline).
    memory : ExperienceMemory, optional
        Cross-environment experience memory. If None, no retrieval.
    exploration : ExplorationStrategy, optional
        If None, uses RandomWalk.
    msr_system : MSRMemSystem, optional
        For stage controller and fingerprint updates.
    use_stage_controller : bool
        Whether to use the 3-stage progressive strategy.
    low_threshold_control : bool
        Diagnostic: use artificially low thresholds.
    config : TransferConfig, optional
        If None, uses defaults.
    seed : int
    """
    if config is None:
        config = TransferConfig()
    if exploration is None:
        exploration = RandomWalk()

    rng = np.random.default_rng(seed)
    n_obs = new_env.n_obs
    n_actions = new_env.n_actions

    # Initialize online CSCG
    online_cscg = OnlineCSCG(
        n_obs=n_obs,
        n_actions=n_actions,
        n_clones=n_clones,
        seed=seed,
    )

    # Stage controller
    if use_stage_controller and msr_system is not None:
        if low_threshold_control:
            from utr_core.msr_mem import make_low_threshold_controller
            stage_ctrl = make_low_threshold_controller()
        else:
            stage_ctrl = msr_system.stage_controller
    else:
        stage_ctrl = None

    # Tracking
    visited_states: set = set()
    discovered_edges: set = set()  # (obs_cur, obs_next) pairs
    timecourse_rows: List[Dict] = []
    current_trajectory_obs = []
    current_trajectory_act = []
    current_trajectory_state = []

    # Start from random position
    free_list = list(new_env.free)
    start_pos = free_list[rng.integers(len(free_list))]
    state = new_env.state_to_idx[start_pos]
    obs = int(new_env.observe(start_pos))
    current_pos = start_pos
    visited_states.add(state)

    # Main loop
    step = 0
    n_retrains = 0
    last_retrain_loglik = -np.inf

    while step < config.total_steps:
        # Get current belief (use prior if no data yet)
        if online_cscg.n_trajectories > 0:
            # Use the current model's prior conditioned on obs
            belief = normalize_vec(online_cscg.model.pi[obs])
        else:
            belief = np.ones(n_clones) / n_clones

        # --- Action selection ---
        diagnostic = {}

        # Memory retrieval (if codebook supports it)
        mem_scores = None
        mem_weight = 0.0
        retrieval_quality = 0.0

        if memory is not None and codebook is not None and codebook.supports_cross_env_retrieval():
            g_t = codebook.get_retrieval_vector(obs, belief)
            if g_t is not None:
                Q_mem = memory.compute_q_mem(
                    g_t, n_actions, top_k=config.top_k_retrieval
                )
                if Q_mem is not None:
                    mem_scores = Q_mem

                    # Compute retrieval quality
                    sim, _, _, _ = memory.retrieve(g_t, top_k=config.top_k_retrieval)
                    if len(sim) > 0:
                        retrieval_quality = float(np.mean(sim))

                    # Compute memory weight
                    if stage_ctrl is not None:
                        # Use confidence-based weighting
                        bar_kappa = 0.5  # default if no confidence available
                        mem_weight = stage_ctrl.memory_weight(bar_kappa)
                    else:
                        mem_weight = 1.0

                    diagnostic["Q_mem"] = Q_mem.tolist()

        # Update composite exploration with memory scores
        if isinstance(exploration, CompositeExploration) and mem_scores is not None:
            exploration.set_memory_scores(mem_scores, mem_weight)
            diagnostic["mem_weight"] = mem_weight
            diagnostic["retrieval_quality"] = retrieval_quality

        # Update IG exploration with current model
        if isinstance(exploration, InformationGainExploration):
            exploration.update_model(online_cscg.model)
        elif isinstance(exploration, CompositeExploration):
            base = exploration.base
            if isinstance(base, InformationGainExploration):
                base.update_model(online_cscg.model)

        # Select action
        action, act_diag = exploration.select_action(
            new_env, state, obs, belief, visited_states, rng
        )
        diagnostic.update(act_diag)

        # --- Execute action (unified for GridEnv and SimpleGridEnv) ---
        action_str = ["U", "D", "L", "R"][action] if action < 4 else "U"
        dr, dc = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}[action_str]
        next_pos = (current_pos[0] + dr, current_pos[1] + dc)

        if next_pos not in new_env.state_to_idx:
            # Wall collision — stay in place
            next_pos = current_pos

        state_next = new_env.state_to_idx[next_pos]
        obs_next = int(new_env.observe(next_pos))

        visited_states.add(state_next)
        discovered_edges.add((obs, obs_next))

        # Record trajectory step
        current_trajectory_obs.append(obs)
        current_trajectory_act.append(action)
        current_trajectory_state.append(state)

        # --- Periodic evaluation ---
        if step > 0 and step % config.eval_interval == 0:
            eval_metrics = _compute_eval_metrics(
                online_cscg=online_cscg,
                new_env=new_env,
                visited_states=visited_states,
                discovered_edges=discovered_edges,
                step=step,
                n_clones=n_clones,
                diagnostic=diagnostic,
                stage_ctrl=stage_ctrl,
            )
            timecourse_rows.append(eval_metrics)

        # --- Periodic CSCG retraining ---
        if step > 0 and step % config.cscg_retrain_interval == 0:
            # Finalize current trajectory
            current_trajectory_obs.append(obs_next)
            current_trajectory_state.append(state_next)

            if len(current_trajectory_obs) >= 2:
                traj_obs = np.array(current_trajectory_obs, dtype=int)
                traj_act = np.array(current_trajectory_act, dtype=int)
                traj_state = np.array(current_trajectory_state, dtype=int)
                online_cscg.add_trajectory(traj_obs, traj_act, traj_state)

            retrain_info = online_cscg.retrain(n_iter=config.cscg_retrain_iters)
            n_retrains += 1
            last_retrain_loglik = retrain_info.get("loglik", -np.inf)

            # Reset trajectory buffer
            current_trajectory_obs = []
            current_trajectory_act = []
            current_trajectory_state = []

        # --- Advance state ---
        state = state_next
        obs = obs_next
        current_pos = next_pos
        step += 1

    # Final evaluation
    if step > 0:
        eval_metrics = _compute_eval_metrics(
            online_cscg=online_cscg,
            new_env=new_env,
            visited_states=visited_states,
            discovered_edges=discovered_edges,
            step=step,
            n_clones=n_clones,
            diagnostic=diagnostic,
            stage_ctrl=stage_ctrl,
        )
        timecourse_rows.append(eval_metrics)

    df = pd.DataFrame(timecourse_rows)

    # Summary
    n_free = len(getattr(new_env, "free", []))
    summary = {
        "total_steps": step,
        "final_coverage": len(visited_states) / max(n_free, 1),
        "final_edges_discovered": len(discovered_edges),
        "n_retrains": n_retrains,
        "final_loglik": last_retrain_loglik,
        "final_belief_entropy": float(
            df["belief_entropy"].iloc[-1]
        ) if len(df) > 0 and "belief_entropy" in df else float("nan"),
    }

    return TransferResult(
        timecourse=df,
        summary=summary,
        diagnostics={"seed": seed, "n_clones": n_clones},
    )


# ═══════════════════════════════════════════════════════════════════
# 5. Evaluation Metrics
# ═══════════════════════════════════════════════════════════════════


def _compute_eval_metrics(
    online_cscg: OnlineCSCG,
    new_env: Any,
    visited_states: set,
    discovered_edges: set,
    step: int,
    n_clones: int,
    diagnostic: Dict,
    stage_ctrl: Optional[Any] = None,
) -> Dict[str, float]:
    """Compute all evaluation metrics at a checkpoint."""
    n_free = len(getattr(new_env, "free", []))

    # Belief entropy (from current model prior)
    avg_entropy = 0.0
    for o in range(new_env.n_obs):
        b = normalize_vec(online_cscg.model.pi[o])
        avg_entropy += float(-np.sum(b * np.log(np.clip(b, 1e-12, 1.0))))
    avg_entropy /= max(new_env.n_obs, 1)

    # Position accuracy: use clone_position_map if possible
    position_accuracy = float("nan")
    alias_accuracy = float("nan")
    if online_cscg.n_trajectories >= 10:
        try:
            from utr_core.cscg import clone_position_map, evaluate_cscg
            train_data = online_cscg.get_sequences()
            # Reconstruct (obs, actions, states) for mapping
            mapping = clone_position_map(online_cscg.model, online_cscg.buffer)
            # Quick eval on last few trajectories
            test_data = online_cscg.buffer[-min(5, len(online_cscg.buffer)):]
            eval_result = evaluate_cscg(online_cscg.model, test_data, mapping, new_env)
            position_accuracy = eval_result.get("position_accuracy", float("nan"))
            alias_accuracy = eval_result.get("alias_position_accuracy", float("nan"))
        except Exception:
            pass

    metrics = {
        "step": step,
        "coverage": len(visited_states) / max(n_free, 1),
        "new_edges_discovered": len(discovered_edges),
        "belief_entropy": avg_entropy,
        "position_accuracy": position_accuracy,
        "alias_position_accuracy": alias_accuracy,
        "n_trajectories": online_cscg.n_trajectories,
        "total_buffer_steps": online_cscg.get_total_steps(),
    }

    # Add diagnostic info
    if "mem_weight" in diagnostic:
        metrics["mem_weight"] = diagnostic["mem_weight"]
    if "retrieval_quality" in diagnostic:
        metrics["retrieval_quality"] = diagnostic["retrieval_quality"]
    if stage_ctrl is not None:
        metrics["stage"] = stage_ctrl.current_stage
        metrics["stage_name"] = stage_ctrl.stage_name()

    return metrics