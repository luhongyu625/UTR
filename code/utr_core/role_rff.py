"""RFF-Preserving MSR-Mem UTR — V4.

Role-conditioned RFF codebook that preserves the full UTR algebra:
  - RFF_role(rho_z)        → complex role code r_z (shared across environments)
  - RFF_instance(env, clone) → complex instance code e_z (per-environment)
  - c_z = normalize(r_z ⊙ e_z)  → full clone RFF code (binding)
  - h_t = Σ b_t(z)·c_z           → environment-internal UTR state
  - s_t = Σ b_t(z)·κ_z·r_z       → role-level UTR trace (cross-environment)
  - delta_s = s_{t+1} ⊙ conj(s_t) → structural change encoding
  - atom_t = s_t ⊙ A(a_t) ⊙ delta_s_t ⊙ Y(y_t)  → bound experience atom

This preserves Theorem 1 (SNR), Proposition 1 (global unitary infeasibility),
and Proposition 2 (non-cumulative noise) — because the RFF encoding, inner-product
decode, and Unbind-Transfer-Rebind loop are unchanged.
Only the clone embedding source changes: from random to role-conditioned.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# ═══════════════════════════════════════════════════════════════
# 1. Role RFF Code
# ═══════════════════════════════════════════════════════════════

@dataclass
class RoleRFFCodebook:
    """Role-conditioned RFF codebook for cross-environment structural alignment.

    Each clone z = (o, k) gets:
      - r_z: structural role RFF code (shared omegas, depends on rho_z)
      - e_z: instance-specific RFF code (depends on env + clone identity)
      - c_z: full clone code = normalize(r_z ⊙ e_z)

    Parameters
    ----------
    r : (O, K, D) complex128 — structural role codes
    e : (O, K, D) complex128 — instance-specific codes
    c : (O, K, D) complex128 — full clone codes (r ⊙ e, normalized)
    omega_role : (D, F) float — shared random frequencies for role RFF
    omega_inst : (D, L) float — random frequencies for instance RFF
    """

    r: np.ndarray  # (O, K, D) complex
    e: np.ndarray  # (O, K, D) complex
    c: np.ndarray  # (O, K, D) complex
    omega_role: np.ndarray  # (D, F)
    omega_inst: np.ndarray  # (D, L)
    D: int = 64
    F: int = 0  # fingerprint dimension
    L: int = 8   # instance embedding dimension

    @classmethod
    def create(
        cls,
        rho: np.ndarray,  # (O, K, F) structural fingerprints
        D: int = 64,
        L: int = 8,
        seed: int = 42,
        omega_role: Optional[np.ndarray] = None,
        omega_inst: Optional[np.ndarray] = None,
    ) -> "RoleRFFCodebook":
        """Create role-conditioned RFF codebook.

        Parameters
        ----------
        rho : (O, K, F) float
            Structural fingerprints (should be normalized to [0,1] per feature).
        D : int
            Output dimension (complex).
        L : int
            Instance embedding dimension.
        seed : int
            Random seed for instance codes.
        omega_role : (D, F) float, optional
            Shared random frequencies for role encoding. If None, creates new ones.
        """
        O, K, F = rho.shape
        rng = np.random.default_rng(seed)

        # === Role RFF codes ===
        if omega_role is None:
            omega_role = rng.normal(0.0, 1.0, size=(D, F)).astype(np.float64)
        # Phase = omega · rho (rho is already [0,1] normalized)
        role_phase = rho @ omega_role.T  # (O, K, D)
        r = np.exp(1j * role_phase) / np.sqrt(D)
        # Normalize to unit complex vectors
        r_norm = np.abs(r).sum(axis=-1, keepdims=True)
        r = r / (r_norm + 1e-12)

        # === Instance RFF codes ===
        if omega_inst is None:
            omega_inst = rng.normal(0.0, 1.0, size=(D, L)).astype(np.float64)
        # Instance embedding: per-clone random vector
        xi = rng.normal(0.0, 1.0, size=(O, K, L)).astype(np.float64)
        # Normalize xi per clone
        xi_norm = np.linalg.norm(xi, axis=-1, keepdims=True)
        xi = xi / (xi_norm + 1e-12)
        inst_phase = xi @ omega_inst.T  # (O, K, D)
        e = np.exp(1j * inst_phase) / np.sqrt(D)
        e_norm = np.abs(e).sum(axis=-1, keepdims=True)
        e = e / (e_norm + 1e-12)

        # === Full clone code: bind role + instance ===
        c = r * e  # element-wise binding in complex domain
        c_norm = np.abs(c).sum(axis=-1, keepdims=True)
        c = c / (c_norm + 1e-12)

        return cls(
            r=r, e=e, c=c,
            omega_role=omega_role, omega_inst=omega_inst,
            D=D, F=F, L=L,
        )

    def encode_h(self, beliefs: np.ndarray, obs_ids: np.ndarray) -> np.ndarray:
        """Encode beliefs → h_t (environment-internal UTR state).

        h_t = Σ b_t[k] · c[obs_t, k]

        Parameters
        ----------
        beliefs : (N, K) float
        obs_ids : (N,) int

        Returns
        -------
        h : (N, D) complex128
        """
        N, K = beliefs.shape
        D = self.D
        h = np.zeros((N, D), dtype=np.complex128)
        for o in np.unique(obs_ids):
            idx = np.where(obs_ids == o)[0]
            h[idx] = beliefs[idx] @ self.c[int(o)]
        return h

    def decode_h(self, h: np.ndarray, obs_ids: np.ndarray) -> np.ndarray:
        """Decode h_t → beliefs via inner product (Unbind).

        b̂_t[k] = Re(h_t^* · c[obs_t, k]), then normalize.
        """
        N = obs_ids.shape[0]
        K = self.c.shape[1]
        b_hat = np.zeros((N, K), dtype=np.float64)
        for o in np.unique(obs_ids):
            idx = np.where(obs_ids == o)[0]
            scores = np.real(h[idx] @ np.conjugate(self.c[int(o)]).T)
            scores = np.clip(scores, 0.0, None)
            s = scores.sum(axis=1, keepdims=True)
            s[s < 1e-12] = 1.0
            b_hat[idx] = scores / s
        return b_hat

    def encode_s(
        self,
        beliefs: np.ndarray,
        obs_ids: np.ndarray,
        kappa: np.ndarray,  # (O, K)
        eps: float = 1e-12,
    ) -> np.ndarray:
        """Encode beliefs → s_t (confidence-gated role-level UTR trace).

        s_t = Σ b_t[k] · κ_{o,k} · r[o, k] / Σ b_t[k] · κ_{o,k}
        """
        N = obs_ids.shape[0]
        D = self.D
        s = np.zeros((N, D), dtype=np.complex128)
        for o in np.unique(obs_ids):
            idx = np.where(obs_ids == o)[0]
            weights = beliefs[idx] * kappa[int(o)][None, :]  # (n, K)
            denom = weights.sum(axis=1, keepdims=True) + eps
            s[idx] = (weights @ self.r[int(o)]) / denom
        # Normalize
        s_norm = np.abs(s).sum(axis=-1, keepdims=True) + eps
        s = s / s_norm
        return s

    def encode_action_code(self, a: int, n_actions: int = 4) -> np.ndarray:
        """Encode action as RFF code for binding.

        Uses a fixed lookup table of D-dimensional complex codes, one per action.
        """
        if not hasattr(self, '_action_codes'):
            rng = np.random.default_rng(12345)
            self._action_codes = {}
            for act in range(n_actions):
                phase = rng.uniform(0, 2 * np.pi, size=self.D)
                code = np.exp(1j * phase) / np.sqrt(self.D)
                code = code / (np.abs(code).sum() + 1e-12)
                self._action_codes[act] = code
        return self._action_codes.get(a, self._action_codes[0])

    def encode_outcome_code(self, outcome: Dict[str, float]) -> np.ndarray:
        """Encode outcome as RFF code for binding.

        Maps key outcome fields (information_gain, discovery, deadend, loop, etc.)
        to a D-dimensional complex code via random projection of the outcome vector.
        """
        if not hasattr(self, '_outcome_omega'):
            rng = np.random.default_rng(67890)
            n_fields = 6  # IG, discovery, deadend, loop, bottleneck, new_region
            self._outcome_omega = rng.normal(0.0, 1.0, size=(self.D, n_fields)).astype(np.float64)

        vec = np.array([
            outcome.get("information_gain", 0.0),
            outcome.get("discovery_rate", 0.0),
            float(outcome.get("is_deadend", False)),
            float(outcome.get("is_loop", False)),
            float(outcome.get("is_bottleneck", False)),
            float(outcome.get("is_new_region", False)),
        ])
        phase = vec @ self._outcome_omega.T
        code = np.exp(1j * phase) / np.sqrt(self.D)
        code = code / (np.abs(code).sum() + 1e-12)
        return code

    def bind_atom(
        self,
        s_t: np.ndarray,      # (D,) complex
        a: int,                # action index
        s_next: np.ndarray,    # (D,) complex
        outcome: Dict[str, float],
    ) -> np.ndarray:
        """Construct a bound UTR experience atom.

        atom = s_t ⊙ A(a) ⊙ delta_s ⊙ Y(outcome)

        where delta_s = s_next ⊙ conj(s_t)
        """
        delta_s = s_next * np.conjugate(s_t)
        delta_s = delta_s / (np.abs(delta_s).sum() + 1e-12)

        a_code = self.encode_action_code(a)
        y_code = self.encode_outcome_code(outcome)

        atom = s_t * a_code * delta_s * y_code
        atom = atom / (np.abs(atom).sum() + 1e-12)
        return atom

    def unbind_delta(self, atom: np.ndarray, s_t: np.ndarray, a: int) -> np.ndarray:
        """Unbind from atom to get predicted structural change.

        predicted_delta = atom ⊙ conj(s_t) ⊙ conj(A(a))
        """
        a_code = self.encode_action_code(a)
        delta_hat = atom * np.conjugate(s_t) * np.conjugate(a_code)
        delta_hat = delta_hat / (np.abs(delta_hat).sum() + 1e-12)
        return delta_hat

    def predict_next_s(self, s_t: np.ndarray, a: int, atom: np.ndarray) -> np.ndarray:
        """Predict s_{t+1} from s_t, action, and a bound atom.

        predicted_s_next = unbind_delta(atom, s_t, a) ⊙ s_t
        """
        delta_hat = self.unbind_delta(atom, s_t, a)
        s_next_hat = delta_hat * s_t
        s_next_hat = s_next_hat / (np.abs(s_next_hat).sum() + 1e-12)
        return s_next_hat

    # ═══════════════════════════════════════════════════════════
    # Unbind → Transfer → Rebind pipeline (V4 §8)
    # ═══════════════════════════════════════════════════════════

    def unbind_query(self, s_t: np.ndarray, graph) -> List[Tuple[float, Any]]:
        """Unbind step: query experience graph with role RFF trace s_t.

        Returns top-K (similarity, prototype) pairs.
        Uses complex inner product (RFF-preserving) for similarity.
        """
        return graph.query(s_t, top_k=5) if graph and graph.prototypes else []

    def transfer_predict(
        self,
        s_t: np.ndarray,
        results: List[Tuple[float, Any]],
        n_actions: int = 4,
    ) -> Dict[int, np.ndarray]:
        """Transfer step: predict s_{t+1} for each action from prototypes.

        For each action a, aggregates predicted next role state from
        matching prototype atoms that contain action a.

        Returns
        -------
        predicted_s_next : dict action → (D,) complex predicted s_{t+1}
        """
        predicted = {}
        for a in range(n_actions):
            weighted_sum = np.zeros(self.D, dtype=np.complex128)
            total_weight = 0.0
            for sim, proto in results:
                # Find atoms in this proto that use action a
                matching_atoms = [atom for atom in proto.atoms if atom.a == a]
                for atom in matching_atoms[:10]:  # limit per proto
                    s_pred = self.predict_next_s(s_t, a, atom.bound_atom)
                    w = float(sim) * proto.confidence
                    weighted_sum += w * s_pred
                    total_weight += w
            if total_weight > 1e-12:
                predicted[a] = weighted_sum / total_weight
            else:
                predicted[a] = s_t.copy()  # no prediction → stay
        return predicted

    def rebind_to_clones(
        self,
        predicted_s_next: np.ndarray,
        obs_id: int,
        kappa: np.ndarray,
    ) -> np.ndarray:
        """Rebind step: map predicted role state to clone-level belief prior.

        For each clone k of observation obs_id, compute:
          score_k = |conj(r[obs, k]) · predicted_s_next| * kappa[obs, k]

        Returns
        -------
        prior : (K,) float — normalized prior over clones for this observation
        """
        K = self.r.shape[1]
        r_obs = self.r[int(obs_id)]  # (K, D) complex
        # Complex inner product magnitude as similarity
        scores = np.abs(np.conjugate(r_obs) @ np.conjugate(predicted_s_next))
        # Weight by kappa
        scores = scores * kappa[int(obs_id)]
        s = scores.sum()
        if s > 1e-12:
            return scores / s
        return np.ones(K) / K

    def action_prior(
        self,
        b_t: np.ndarray,
        obs_t: int,
        kappa: np.ndarray,
        graph,
        n_actions: int = 4,
    ) -> Tuple[np.ndarray, np.ndarray, dict]:
        """Full Unbind → Transfer → Rebind pipeline (V4 §8).

        1. Encode s_t from current belief
        2. Unbind: query experience graph
        3. Transfer: predict s_{t+1}(a) for each action
        4. Rebind: map predictions to clone-level priors

        Returns
        -------
        s_t : (D,) complex — current role state (for diagnostics)
        action_prior_scores : (A,) float — per-action prior score
        diagnostic : dict — retrieval quality, etc.
        """
        # 1. Encode s_t
        s_t = self.encode_s(b_t[None, :], np.array([obs_t]), kappa)[0]
        s_t = s_t / (np.abs(s_t).sum() + 1e-12)

        # 2. Unbind: query graph
        results = self.unbind_query(s_t, graph)
        retrieval_qual = float(np.mean([s for s, _ in results])) if results else 0.0

        # Null-calibrated threshold
        M = sum(len(p.atoms) for p in graph.prototypes) if graph and graph.prototypes else 1
        null_max = np.sqrt(2.0 * np.log(max(M, 2)) / self.D) + 0.15
        null_max = min(null_max, 0.70)

        action_scores = np.zeros(n_actions)

        if retrieval_qual <= null_max:
            return s_t, action_scores, {"retrieval_qual": retrieval_qual, "used_graph": False}

        # 3. Transfer: predict s_{t+1}(a) for each action
        predicted_next = self.transfer_predict(s_t, results, n_actions)

        # 4. Rebind: map to clone prior, score actions by prior entropy
        for a in range(n_actions):
            prior = self.rebind_to_clones(predicted_next[a], obs_t, kappa)
            # Score: low entropy prior = confident prediction = high score
            H = -np.sum(prior * np.log(np.clip(prior, 1e-12, 1.0)))
            H_max = np.log(len(prior))
            confidence = 1.0 - H / (H_max + 1e-12)
            action_scores[a] = float(confidence)

        return s_t, action_scores, {
            "retrieval_qual": retrieval_qual,
            "used_graph": True,
            "action_scores": action_scores.tolist(),
        }


# ═══════════════════════════════════════════════════════════════
# 2. Structural Confidence (kappa)
# ═══════════════════════════════════════════════════════════════

@dataclass
class StructuralConfidence:
    """Per-clone structural confidence kappa_z ∈ [0, 1]."""

    kappa: np.ndarray  # (O, K)

    @classmethod
    def from_model(cls, model, min_visits: int = 10) -> "StructuralConfidence":
        """Compute kappa from CSCG model statistics."""
        O, K, A = model.O, model.K, model.A
        kappa = np.zeros((O, K), dtype=float)
        total_visits = 0.0
        for o in range(O):
            for k in range(K):
                visits = sum(model.T[a, o, k].sum() for a in range(A))
                total_visits += visits
        for o in range(O):
            for k in range(K):
                visits = sum(model.T[a, o, k].sum() for a in range(A))
                kappa[o, k] = min(1.0, np.log(max(visits, 1)) /
                                  np.log(max(total_visits / O / K, 10)))
        return cls(kappa=kappa)

    def bar_kappa(self, b_t: np.ndarray, obs_t: int) -> float:
        """Weighted average of kappa under belief b_t."""
        return float(np.dot(b_t, self.kappa[obs_t]))


# ═══════════════════════════════════════════════════════════════
# 3. Structural Fingerprint
# ═══════════════════════════════════════════════════════════════

@dataclass
class StructuralFingerprint:
    """Per-clone structural fingerprints from CSCG transition graph."""

    rho: np.ndarray  # (O, K, F)
    feature_names: List[str] = field(default_factory=list)
    F: int = 0

    def __post_init__(self):
        self.F = self.rho.shape[2]


def compute_structural_fingerprint(model, env=None) -> StructuralFingerprint:
    """Compute local structural fingerprints from trained CSCG.

    Features per clone (22 dims for A=4):
      - Out-degree per action (A dims)
      - In-degree per action (A dims)
      - Successor entropy per action (A dims)
      - Predecessor entropy per action (A dims)
      - Self-return probability per action (A dims)
      - Effective action count (1 dim)
      - Prior bias (1 dim)
    Total: 5*A + 2
    """
    O, A, K = model.O, model.A, model.K
    F_per_dim = 5 * A + 2
    rho = np.zeros((O, K, F_per_dim), dtype=np.float32)
    feature_names = []

    for a in range(A):
        feature_names.append(f"out_deg_a{a}")
    for a in range(A):
        feature_names.append(f"in_deg_a{a}")
    for a in range(A):
        feature_names.append(f"succ_ent_a{a}")
    for a in range(A):
        feature_names.append(f"pred_ent_a{a}")
    for a in range(A):
        feature_names.append(f"self_ret_a{a}")
    feature_names.append("n_eff_actions")
    feature_names.append("prior_bias")

    for o in range(O):
        for k in range(K):
            idx = 0

            for a in range(A):
                rho[o, k, idx] = model.T[a, o, k].sum()
                idx += 1

            for a in range(A):
                rho[o, k, idx] = model.T[a, :, :, o, k].sum()
                idx += 1

            for a in range(A):
                dist = model.T[a, o, k].flatten()
                s = dist.sum() + 1e-12
                dist = dist / s
                H = -np.sum(dist * np.log(np.clip(dist, 1e-12, 1.0)))
                rho[o, k, idx] = H / np.log(O * K + 1)
                idx += 1

            for a in range(A):
                dist = model.T[a, :, :, o, k].flatten()
                s = dist.sum() + 1e-12
                dist = dist / s
                H = -np.sum(dist * np.log(np.clip(dist, 1e-12, 1.0)))
                rho[o, k, idx] = H / np.log(O * K + 1)
                idx += 1

            for a in range(A):
                rho[o, k, idx] = model.T[a, o, k, o, k]
                idx += 1

            masses = np.array([model.T[a, o, k].sum() for a in range(A)])
            masses = masses / (masses.sum() + 1e-12)
            H_act = -np.sum(masses * np.log(np.clip(masses, 1e-12, 1.0)))
            rho[o, k, idx] = H_act / np.log(A + 1e-12)
            idx += 1

            rho[o, k, idx] = np.log(max(model.pi[o, k], 1e-12))
            idx += 1

    # Normalize to [0, 1]
    for f in range(F_per_dim):
        f_min = rho[:, :, f].min()
        f_max = rho[:, :, f].max()
        if f_max > f_min:
            rho[:, :, f] = (rho[:, :, f] - f_min) / (f_max - f_min)

    return StructuralFingerprint(rho=rho, feature_names=feature_names)
