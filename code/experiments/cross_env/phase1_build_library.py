"""Phase 1: Train CSCG+UTR on Fig7d variants B/C/D, Build V3 Experience Graph.

Scene A (seed=42): target, NOT trained.
Scenes B/C/D (seeds=43/44/45): same 4x4 grid topology, different observation aliasing.
  Trained independently. UTR atoms → segments → prototypes → experience graph.

V3: UTR is the experience construction space, not just a retrieval key.
"""

from __future__ import annotations

import argparse, json, os, sys, time, random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np

# Import V3 experience graph (direct import avoids utr_core/__init__.py pandas dep)
_experiment_dir = os.path.dirname(os.path.abspath(__file__))
_utr_core_dir = os.path.join(os.path.dirname(os.path.dirname(_experiment_dir)), "utr_core")
sys.path.insert(0, _utr_core_dir)
from experience_graph import (
    UTRExperienceAtom, ExperienceGraphBuilder, UTRExperienceGraph,
)


# =====================================================================
# 1. Minimal Environment (from transfer_experiment_scenes.py)
# =====================================================================

ACTIONS = ["U", "D", "L", "R"]
DIRS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


class SimpleGridEnv:
    def __init__(self, name, grid):
        self.name = name
        self.grid = grid
        self.H = len(grid)
        self.W = len(grid[0])
        self.free = []
        self.obs_char = {}
        for r, row in enumerate(grid):
            for c, ch in enumerate(row):
                if ch != "#":
                    self.free.append((r, c))
                    self.obs_char[(r, c)] = ch
        self.state_to_idx = {s: i for i, s in enumerate(self.free)}
        self.idx_to_state = {i: s for s, i in self.state_to_idx.items()}
        symbols = sorted(set(self.obs_char.values()))
        self.obs_symbols = symbols
        self.obs_to_id = {o: i for i, o in enumerate(symbols)}
        self.id_to_obs = {i: o for o, i in self.obs_to_id.items()}
        self.n_obs = len(symbols)
        self.n_actions = len(ACTIONS)
        self.action_to_id = {a: i for i, a in enumerate(ACTIONS)}
        self.id_to_action = {i: a for a, i in self.action_to_id.items()}

    def observe(self, state):
        return self.obs_to_id[self.obs_char[state]]

    def step(self, state, action):
        dr, dc = DIRS[action]
        nxt = (state[0] + dr, state[1] + dc)
        return nxt if nxt in self.state_to_idx else state

    def alias_stats(self):
        counts = Counter(self.obs_char.values())
        return {"n_positions": len(self.free), "n_obs_symbols": self.n_obs,
                "max_alias": max(counts.values())}


# =====================================================================
# 2. Scene Builder: Fig7d 4x4 Grid Maze
# =====================================================================


def make_scene_a(room_size=5, corridor_width=1, n_obs=8, seed=42):
    """Scene A: 4x4 grid hierarchical maze."""
    rng = np.random.default_rng(seed)
    symbols = [chr(ord("A") + i) for i in range(n_obs)]
    n_rooms = 4
    tw = n_rooms * room_size + (n_rooms + 1) * corridor_width
    th = tw
    grid = np.full((th, tw), "#", dtype="U1")
    room_pos = []
    for rr in range(n_rooms):
        for rc in range(n_rooms):
            sr = corridor_width + rr * (room_size + corridor_width)
            sc = corridor_width + rc * (room_size + corridor_width)
            room_pos.append((sr, sc, sr + room_size, sc + room_size))
            for r in range(sr, sr + room_size):
                for c in range(sc, sc + room_size):
                    grid[r, c] = rng.choice(symbols)
    # Horizontal corridors
    for rr in range(n_rooms):
        for rc in range(n_rooms - 1):
            rp = room_pos[rr * n_rooms + rc]
            cr_s = rp[0] + room_size // 2 - corridor_width // 2
            for r in range(cr_s, cr_s + corridor_width):
                for c in range(rp[3], rp[3] + corridor_width):
                    if 0 <= r < th and 0 <= c < tw:
                        grid[r, c] = rng.choice(symbols)
    # Vertical corridors
    for rr in range(n_rooms - 1):
        for rc in range(n_rooms):
            rp = room_pos[rr * n_rooms + rc]
            cc_s = rp[1] + room_size // 2 - corridor_width // 2
            for c in range(cc_s, cc_s + corridor_width):
                for r in range(rp[2], rp[2] + corridor_width):
                    if 0 <= r < th and 0 <= c < tw:
                        grid[r, c] = rng.choice(symbols)
    return SimpleGridEnv("scene_A", ["".join(row) for row in grid])


# =====================================================================
# 3. CSCG Model (from utr_core/cscg.py)
# =====================================================================

class ActionClonedHMM:
    def __init__(self, n_obs, n_actions, n_clones, pseudocount=1e-4, seed=0):
        self.O = n_obs
        self.A = n_actions
        self.K = n_clones
        self.pseudocount = pseudocount
        rng = np.random.default_rng(seed)
        self.T = rng.gamma(1.0, 1.0, size=(self.A, self.O, self.K, self.O, self.K))
        self.T /= self.T.sum(axis=(3, 4), keepdims=True)
        self.pi = np.ones((self.O, self.K), dtype=float) / self.K

    def e_step_sequence(self, obs, actions):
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
        gs = gamma.sum(axis=1, keepdims=True)
        gamma = np.divide(gamma, gs, out=np.ones_like(gamma) / K, where=gs > 0)
        xis = []
        for t in range(T_len - 1):
            M = self.T[actions[t], obs[t], :, obs[t + 1], :]
            xi = alpha[t][:, None] * M * beta[t + 1][None, :]
            s = xi.sum()
            xi = xi / s if (s > 0 and np.isfinite(s)) else np.ones((K, K)) / (K * K)
            xis.append(xi)
        loglik = float(np.sum(np.log(scales)))
        return gamma, xis, loglik

    def fit(self, sequences, n_iter=40):
        history = []
        for _ in range(n_iter):
            counts = np.full_like(self.T, self.pseudocount)
            pi_c = np.full_like(self.pi, self.pseudocount)
            ll = 0.0
            for obs, actions in sequences:
                gamma, xis, seq_ll = self.e_step_sequence(obs, actions)
                ll += seq_ll
                pi_c[obs[0]] += gamma[0]
                for t, xi in enumerate(xis):
                    counts[actions[t], obs[t], :, obs[t + 1], :] += xi
            self.T = counts / counts.sum(axis=(3, 4), keepdims=True)
            self.pi = pi_c / pi_c.sum(axis=1, keepdims=True)
            history.append(ll)
        return history

    def viterbi(self, obs, actions):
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

    def sequence_loglik(self, obs, actions):
        _, _, ll = self.e_step_sequence(obs, actions)
        return ll


def generate_dataset(env, n_seq, length, seed):
    rng = random.Random(seed)
    data = []
    for _ in range(n_seq):
        state = rng.choice(env.free)
        obs = [env.observe(state)]
        states = [env.state_to_idx[state]]
        actions = []
        for _ in range(length - 1):
            a = rng.choice(ACTIONS)
            state = env.step(state, a)
            actions.append(env.action_to_id[a])
            obs.append(env.observe(state))
            states.append(env.state_to_idx[state])
        data.append((np.array(obs, dtype=np.int64),
                      np.array(actions, dtype=np.int64),
                      np.array(states, dtype=np.int64)))
    return data


def clone_position_map(model, train_data):
    counts: Dict[Tuple, Counter] = defaultdict(Counter)
    obs_state_counts: Dict[int, Counter] = defaultdict(Counter)
    for obs, actions, states in train_data:
        path = model.viterbi(obs, actions)
        for o, k, st in zip(obs, path, states):
            counts[(int(o), int(k))][int(st)] += 1
            obs_state_counts[int(o)][int(st)] += 1
    mapping = {}
    for o in range(model.O):
        default_s = obs_state_counts[o].most_common(1)[0][0]
        for k in range(model.K):
            mapping[(o, k)] = (
                counts[(o, k)].most_common(1)[0][0]
                if counts[(o, k)] else default_s
            )
    return mapping


def evaluate_cscg(model, data, mapping, env):
    obs_states: Dict[int, set] = defaultdict(set)
    for s in env.free:
        obs_states[env.observe(s)].add(env.state_to_idx[s])
    aliased = {o for o, sts in obs_states.items() if len(sts) > 1}
    total = correct = alias_t = alias_c = 0
    ll = n_steps = 0.0
    for obs, actions, states in data:
        path = model.viterbi(obs, actions)
        ll += model.sequence_loglik(obs, actions)
        n_steps += len(obs)
        for o, k, st in zip(obs, path, states):
            pred = mapping.get((int(o), int(k)), -1)
            total += 1
            correct += int(pred == int(st))
            if int(o) in aliased:
                alias_t += 1
                alias_c += int(pred == int(st))
    return {
        "position_accuracy": correct / total if total else 0.0,
        "alias_position_accuracy": alias_c / alias_t if alias_t else float("nan"),
        "loglik_per_step": ll / n_steps if n_steps else float("nan"),
    }


def train_cscg_model(env, train_n, test_n, length, n_iter, restarts, seed=7,
                     seed_offset=0, clone_override=None):
    train_data = generate_dataset(env, train_n, length, seed + seed_offset)
    test_data = generate_dataset(env, test_n, length, seed + 10000 + seed_offset)
    train_seqs = [(obs, actions) for obs, actions, _ in train_data]
    K = clone_override if clone_override is not None else int(env.alias_stats()["max_alias"])
    best = None
    for r in range(restarts):
        model = ActionClonedHMM(env.n_obs, env.n_actions, K, seed=seed + seed_offset + 31 * r)
        hist = model.fit(train_seqs, n_iter=n_iter)
        if best is None or hist[-1] > best[0]:
            best = (hist[-1], model, hist, r)
    assert best is not None
    _, model, history, best_r = best
    mapping = clone_position_map(model, train_data)
    return model, mapping, train_data, test_data, history, best_r


# =====================================================================
# 4. Structural Fingerprint Computation (minimal from msr_mem.py)
# =====================================================================

@dataclass
class StructuralFingerprint:
    rho: np.ndarray  # (O, K, F)
    feature_names: List[str]
    F: int = field(init=False)

    def __post_init__(self):
        self.F = self.rho.shape[2]


@dataclass
class StructuralConfidence:
    kappa: np.ndarray  # (O, K)

    def bar_kappa(self, b_t, obs_t):
        return float(np.dot(b_t, self.kappa[obs_t]))

    @classmethod
    def from_model(cls, model, min_visits=10):
        K = model.K
        O = model.O
        kappa = np.zeros((O, K), dtype=float)
        total_visits = 0
        for o in range(O):
            for k in range(K):
                visits = 0
                for a in range(model.A):
                    transition_strength = model.T[a, o, k].sum()
                    visits += transition_strength
                total_visits += visits
                # Confidence based on visit count (log scale)
                kappa[o, k] = min(1.0, np.log(max(visits, 1)) /
                                  np.log(max(total_visits / O / K, 10)))
        return cls(kappa=kappa)


def normalize_vec(v):
    s = v.sum()
    return v / s if s > 0 else np.ones_like(v) / len(v)


def normalize_rows(M):
    s = M.sum(axis=1, keepdims=True)
    return np.divide(M, s, out=np.full_like(M, 1.0 / M.shape[1]), where=s > 0)


def compute_structural_fingerprint(model, env=None):
    """Compute local structural fingerprint for each clone.
    
    Features (per clone):
    - Out-degree per action (A dims)
    - In-degree per action (A dims)  
    - Successor entropy per action (A dims)
    - Predecessor entropy per action (A dims)
    - Self-return probability per action (A dims)
    - Number of effective actions (1 dim)
    - Prior bias (1 dim)
    Total: 5*A + 2 dims
    """
    O, A, K = model.O, model.A, model.K
    F_per_dim = 5 * A + 2
    rho = np.zeros((O, K, F_per_dim), dtype=np.float32)
    feature_names = []
    
    for a in range(A):
        feature_names.append(f"out_degree_a{a}")
    for a in range(A):
        feature_names.append(f"in_degree_a{a}")
    for a in range(A):
        feature_names.append(f"succ_entropy_a{a}")
    for a in range(A):
        feature_names.append(f"pred_entropy_a{a}")
    for a in range(A):
        feature_names.append(f"self_return_a{a}")
    feature_names.append("n_effective_actions")
    feature_names.append("prior_bias")
    
    for o in range(O):
        for k in range(K):
            idx = 0
            
            # Out-degree per action (sum of outgoing transition mass)
            for a in range(A):
                out_mass = model.T[a, o, k].sum()
                rho[o, k, idx] = out_mass
                idx += 1
            
            # In-degree per action (sum of incoming transition mass)
            for a in range(A):
                in_mass = model.T[a, :, :, o, k].sum()
                rho[o, k, idx] = in_mass
                idx += 1
            
            # Successor entropy per action
            for a in range(A):
                dist = model.T[a, o, k].flatten()
                dist = dist / (dist.sum() + 1e-12)
                H = -np.sum(dist * np.log(np.clip(dist, 1e-12, 1.0)))
                H_max = np.log(O * K)
                rho[o, k, idx] = H / H_max if H_max > 0 else 0.0
                idx += 1
            
            # Predecessor entropy per action
            for a in range(A):
                dist = model.T[a, :, :, o, k].flatten()
                dist = dist / (dist.sum() + 1e-12)
                H = -np.sum(dist * np.log(np.clip(dist, 1e-12, 1.0)))
                H_max = np.log(O * K)
                rho[o, k, idx] = H / H_max if H_max > 0 else 0.0
                idx += 1
            
            # Self-return probability
            for a in range(A):
                rho[o, k, idx] = model.T[a, o, k, o, k]
                idx += 1
            
            # Number of effective actions (entropy of action distribution)
            action_masses = np.array([model.T[a, o, k].sum() for a in range(A)])
            action_masses = action_masses / (action_masses.sum() + 1e-12)
            H_act = -np.sum(action_masses * np.log(np.clip(action_masses, 1e-12, 1.0)))
            H_act_max = np.log(A)
            rho[o, k, idx] = H_act / H_act_max if H_act_max > 0 else 0.0
            idx += 1
            
            # Prior bias
            rho[o, k, idx] = np.log(max(model.pi[o, k], 1e-12))
            idx += 1
    
    # Normalize each feature to [0, 1] range
    for f in range(F_per_dim):
        f_min = rho[:, :, f].min()
        f_max = rho[:, :, f].max()
        if f_max > f_min:
            rho[:, :, f] = (rho[:, :, f] - f_min) / (f_max - f_min)
    
    return StructuralFingerprint(rho=rho, feature_names=feature_names)


# =====================================================================
# 5. MSR-Mem Codebook (minimal from msr_mem.py)
# =====================================================================

@dataclass
class SharedProjection:
    W: np.ndarray  # (F, D)
    input_dim: int
    output_dim: int

    @classmethod
    def create(cls, input_dim, output_dim, seed=42):
        rng = np.random.default_rng(seed)
        W = rng.normal(0, 1.0 / np.sqrt(input_dim), size=(input_dim, output_dim))
        return cls(W=W.astype(np.float32), input_dim=input_dim, output_dim=output_dim)

    def project(self, rho_flat):
        # rho_flat: (N, F) -> (N, D)
        return rho_flat @ self.W


@dataclass
class MSRMemCodebook:
    u: np.ndarray  # (O, K, D) structural role vectors
    c: np.ndarray  # (O, K, D) full clone vectors
    xi: np.ndarray  # (O, K, D) clone-specific residuals

    def encode_g(self, b_t, obs_t, confidence):
        """Confidence-gated structural encoding g_t."""
        u_obs = self.u[obs_t]  # (K, D)
        kappa = confidence.kappa[obs_t]  # (K,)
        numerator = np.dot(b_t * kappa, u_obs)
        denominator = np.dot(b_t, kappa) + 1e-12
        g_t = numerator / denominator
        # Normalize
        g_norm = np.linalg.norm(g_t)
        return g_t / g_norm if g_norm > 1e-12 else g_t

    def encode_h(self, b_t, obs_t):
        """UTR encode: belief → superposition vector h_t."""
        return b_t @ self.c[obs_t]  # (D,)

    def decode_h(self, h, obs_t):
        """UTR decode: superposition → approximate belief b̂_t via inner product."""
        scores = h @ self.c[obs_t].T  # (K,)
        return normalize_vec(np.maximum(scores, 0.0))

    @classmethod
    def create(cls, fingerprint, projection, beta=0.5, gamma=1.0, seed=0):
        O, K, F = fingerprint.rho.shape
        D = projection.output_dim
        rng = np.random.default_rng(seed)
        rho_flat = fingerprint.rho.reshape(-1, F)
        u_flat = projection.project(rho_flat)
        u = u_flat.reshape(O, K, D)
        u_norm = np.linalg.norm(u, axis=-1, keepdims=True)
        u = np.divide(u, u_norm, out=np.zeros_like(u), where=u_norm > 0)
        xi = rng.normal(0, 1.0, size=(O, K, D)).astype(np.float32)
        xi_norm = np.linalg.norm(xi, axis=-1, keepdims=True)
        xi = np.divide(xi, xi_norm, out=np.zeros_like(xi), where=xi_norm > 0)
        c = beta * u + gamma * xi
        c_norm = np.linalg.norm(c, axis=-1, keepdims=True)
        c = np.divide(c, c_norm, out=np.zeros_like(c), where=c_norm > 0)
        return cls(u=u, c=c, xi=xi)


# =====================================================================
# 6. V3 Experience Memory (atoms → graph)
# =====================================================================

class ExperienceMemory:
    """V3: stores UTR experience atoms, feeds into ExperienceGraphBuilder."""

    def __init__(self):
        self.experiences: List[UTRExperienceAtom] = []

    def __len__(self):
        return len(self.experiences)

    def add(self, atom: UTRExperienceAtom):
        self.experiences.append(atom)


def _compute_outcome(env, state_cur, state_next, b_t, b_next, t, T_len):
    """Compute V3 structured outcome for a transition."""
    H_cur = float(-np.sum(b_t * np.log(np.clip(b_t, 1e-12, 1.0))))
    H_next = float(-np.sum(b_next * np.log(np.clip(b_next, 1e-12, 1.0))))
    moved = float(state_cur != state_next)
    return {
        "moved": moved,
        "delta_entropy": float(H_cur - H_next),
        "information_gain": max(0.0, H_cur - H_next),
        "is_deadend": False,  # detected by segment extraction
        "is_loop": False,
        "is_bottleneck": False,
        "is_new_region": moved > 0.5,
        "progress": float(t / max(T_len - 1, 1)),
    }


# =====================================================================
# 7. MSR-Mem System (minimal)
# =====================================================================

@dataclass
class MSRMemSystem:
    """MSR-Mem system for Phase 1: CSCG training + UTR experience collection.

    Phase 2 (V3) will add prototype clustering and experience graph."""
    D: int
    projection: Optional[SharedProjection] = None
    memory: ExperienceMemory = field(default_factory=ExperienceMemory)
    environment_count: int = 0

    @classmethod
    def create(cls, D=64, seed=42):
        return cls(D=D)

    def compute_fingerprint(self, model, env=None):
        return compute_structural_fingerprint(model, env)

    def compute_confidence(self, model, fingerprint, rng_seed=0):
        return StructuralConfidence.from_model(model)

    def register_environment(self, model, fingerprint, confidence=None):
        if self.projection is None:
            self.projection = SharedProjection.create(
                input_dim=fingerprint.F, output_dim=self.D, seed=42)
        if confidence is None:
            confidence = self.compute_confidence(model, fingerprint)
        codebook = MSRMemCodebook.create(
            fingerprint=fingerprint, projection=self.projection,
            beta=0.5, gamma=1.0, seed=self.environment_count * 1000)
        self.environment_count += 1
        return codebook

    def build_experience_memory(self, codebook, model, confidence, trajectories, env):
        """Build experience memory using UTR online loop (not exact CSCG).

        This is the critical design choice: experiences are recorded from
        UTR's *approximate* belief (h_t → b̂_t), not from CSCG's exact belief.
        This means Phase 2 retrieval uses the same noisy UTR beliefs,
        making the comparison fair.

        UTR loop: h_t → Unbind → b̂_t → Transfer → Rebind → h_{t+1}
        """
        for traj_id, (obs, actions, states) in enumerate(trajectories):
            T_len = len(obs)
            K = model.K

            # t=0: start with exact belief (only at t=0, as ground truth seed)
            b_hat = normalize_vec(model.pi[obs[0]])
            h = codebook.encode_h(b_hat, obs[0])

            for t in range(T_len - 1):
                # ── ① Unbind: superposition → approximate belief ──
                b_hat = codebook.decode_h(h, obs[t])

                # ── Record experience from UTR belief ──
                g_t = codebook.encode_g(b_hat, obs[t], confidence)
                a_t = actions[t]
                obs_next = obs[t + 1]
                conf_t = confidence.bar_kappa(b_hat, int(obs[t]))

                # ── ② Transfer: propagate through CSCG ──
                M = model.T[int(a_t), int(obs[t]), :, int(obs_next), :]
                b_next = normalize_rows(b_hat[None, :] @ M)[0]

                # ── ③ Rebind: encode propagated belief ──
                h = codebook.encode_h(b_next, obs_next)

                # ── Record V3 UTRExperienceAtom ──
                outcome = _compute_outcome(
                    env, states[t], states[t + 1], b_hat, b_next, t, T_len)
                g_t_next = codebook.encode_g(b_next, obs_next, confidence)

                atom = UTRExperienceAtom(
                    g_t=g_t.copy(),
                    a=int(a_t),
                    g_next=g_t_next.copy(),
                    delta_g=g_t_next - g_t,
                    delta_entropy=outcome["delta_entropy"],
                    information_gain=outcome["information_gain"],
                    moved=bool(outcome["moved"]),
                    is_deadend=outcome["is_deadend"],
                    is_loop=outcome["is_loop"],
                    is_bottleneck=outcome["is_bottleneck"],
                    is_new_region=outcome["is_new_region"],
                    kappa_state=conf_t,
                    confidence=conf_t,
                    env_id=self.environment_count,
                    traj_id=traj_id,
                    t=t,
                )
                self.memory.add(atom)


# =====================================================================
# 8. Main
# =====================================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", type=str, default="outputs/phase1_library")
    p.add_argument("--D", type=int, default=64)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--train-n", type=int, default=50)
    p.add_argument("--seq-len", type=int, default=2000)
    p.add_argument("--n-iter", type=int, default=50)
    p.add_argument("--restarts", type=int, default=3)
    p.add_argument("--mem-trajs", type=int, default=100)
    p.add_argument("--mem-len", type=int, default=500)
    p.add_argument("--test-n", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    if args.quick:
        args.train_n, args.seq_len, args.n_iter, args.restarts = 20, 500, 20, 1
        args.D = 32
        args.mem_trajs, args.mem_len = 30, 200
        print("[QUICK MODE]")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    cfg["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(outdir / "config.json", "w") as f:
        json.dump(cfg, f, indent=2, default=str)

    # ── Scene A: Target (seed 42), NOT used for training ──────
    # ── Scenes B/C/D: Same topology, different alias patterns ──
    base_seed = args.seed  # 42 → A is target
    train_seeds = [base_seed + 1, base_seed + 2, base_seed + 3]  # 43,44,45 → B,C,D

    print("\n" + "=" * 60)
    print("Step 1: Training CSCG on Fig7d variants B, C, D")
    print("  Target (A): seed={} | Training: seeds={}".format(base_seed, train_seeds))
    print("=" * 60)

    envs, models, accs = [], [], []
    
    for i, s in enumerate(train_seeds):
        label = chr(ord("B") + i)  # B, C, D
        env = make_scene_a(room_size=5, n_obs=8, seed=s)
        stats = env.alias_stats()
        print(f"\n  Scene {label} (seed={s}): {env.H}x{env.W}, "
              f"free={stats['n_positions']}, max_alias={stats['max_alias']}")

        model, mapping, train_d, test_d, hist, best_r = train_cscg_model(
            env, args.train_n, args.test_n, args.seq_len,
            args.n_iter, args.restarts, seed=s + 100)
        acc = evaluate_cscg(model, test_d, mapping, env)["position_accuracy"]
        print(f"    K={model.K}, loglik={hist[-1]:.1f}, test_acc={acc:.3f}")

        envs.append(env)
        models.append(model)
        accs.append(acc)

    # ── Fingerprints + Codebooks + Experience Memory ──────────
    print("\n" + "=" * 60)
    print("Step 2-3: Fingerprints + Shared Codebooks + Experience Library")
    print("=" * 60)

    system = MSRMemSystem.create(D=args.D, seed=args.seed)
    all_cb, all_conf = [], []

    for i, (env, model, acc) in enumerate(zip(envs, models, accs)):
        label = chr(ord("B") + i)
        fp = system.compute_fingerprint(model, env)
        conf = system.compute_confidence(model, fp, rng_seed=train_seeds[i])
        cb = system.register_environment(model, fp, conf)
        all_cb.append(cb)
        all_conf.append(conf)
        print(f"\n  Scene {label}: F={fp.F}, mean_kappa={float(conf.kappa.mean()):.3f}")
        print(f"    u_z: {cb.u.shape}, c_z: {cb.c.shape}")

        mem_trajs = generate_dataset(env, args.mem_trajs, args.mem_len, args.seed)
        system.build_experience_memory(cb, model, conf, mem_trajs, env)
        print(f"    Added {len(mem_trajs)} trajectories, total memory: {len(system.memory)}")

    # ── Build V3 Experience Graph ──────────────────────────────
    print("\n" + "=" * 60)
    print("Step 3.5: Building V3 Experience Graph (atoms → prototypes → graph)")
    print("=" * 60)

    builder = ExperienceGraphBuilder(D=args.D, n_prototypes=20, seed=args.seed)
    builder.add_atoms(system.memory.experiences)
    print(f"  Collected {len(builder.atoms)} atoms from {len(train_seeds)} environments")

    # Extract segments
    segments = builder.extract_segments(window_size=5, entropy_threshold=0.3)
    print(f"  Extracted {len(segments)} multi-step segments")

    # Build prototypes and graph
    graph = builder.build_graph()
    graph.finalize()
    print(f"  Built {graph.n_prototypes} prototypes in UTR experience graph")
    for p in graph.prototypes[:5]:
        top_action = int(np.argmax(p.action_distribution()))
        print(f"    Proto {p.prototype_id}: {p.atom_count} atoms, "
              f"{p.source_env_count} envs, conf={p.prototype_confidence:.2f}, "
              f"top_action={top_action}")

    # ── Save ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Step 4: Saving")
    print("=" * 60)

    save_data = {
        "config": cfg,
        "share": {
            "projection_W": system.projection.W.tolist(),
            "input_dim": system.projection.input_dim,
            "output_dim": system.projection.output_dim,
        },
        "target": {"seed": base_seed, "H": 25, "W": 25, "n_obs": 8},
        "training": {
            chr(ord("B") + i): {
                "seed": train_seeds[i],
                "test_accuracy": float(accs[i]),
                "n_clones": int(models[i].K),
            }
            for i in range(len(train_seeds))
        },
        "memory_size": len(system.memory),
        "v3_graph": {
            "n_prototypes": graph.n_prototypes,
            "n_atoms": len(builder.atoms),
            "n_segments": len(segments),
            "n_segment_events": Counter(s.event_type for s in segments),
        },
    }

    with open(outdir / "phase1_metadata.json", "w") as f:
        json.dump(save_data, f, indent=2, default=str)

    # Save numpy tensors
    npz_data = {"W": system.projection.W}
    for i in range(len(train_seeds)):
        label = chr(ord("B") + i)
        npz_data[f"T_{label}"] = models[i].T
        npz_data[f"pi_{label}"] = models[i].pi
        npz_data[f"u_{label}"] = all_cb[i].u
        npz_data[f"c_{label}"] = all_cb[i].c
        npz_data[f"kappa_{label}"] = all_conf[i].kappa
    # V3 graph data
    npz_data["proto_centers"] = np.stack([p.center for p in graph.prototypes]) if graph.prototypes else np.zeros((0, args.D))
    npz_data["proto_actions"] = np.stack([p.action_distribution() for p in graph.prototypes]) if graph.prototypes else np.zeros((0, 4))
    npz_data["proto_confidences"] = np.array([p.prototype_confidence for p in graph.prototypes])
    npz_data["proto_atom_counts"] = np.array([p.atom_count for p in graph.prototypes])
    npz_data["proto_source_envs"] = np.array([p.source_env_count for p in graph.prototypes])
    npz_data[f"seed_{label}"] = np.array(train_seeds[i])
    np.savez(outdir / "phase1_data.npz", **npz_data)

    # V3 atom records (lightweight JSON for inspection)
    exp_records = []
    for atom in system.memory.experiences[:1000]:  # cap at 1000 for JSON
        exp_records.append({
            "g_t_norm": float(np.linalg.norm(atom.g_t)),
            "a": atom.a,
            "delta_entropy": float(atom.delta_entropy),
            "information_gain": float(atom.information_gain),
            "moved": atom.moved,
            "is_deadend": atom.is_deadend,
            "is_new_region": atom.is_new_region,
            "kappa_state": float(atom.kappa_state),
            "env_id": atom.env_id,
            "traj_id": atom.traj_id,
            "t": atom.t,
        })
    with open(outdir / "experience_atoms_sample.json", "w") as f:
        json.dump(exp_records, f, indent=2)

    print(f"  Saved to {outdir}/")
    print(f"    phase1_metadata.json")
    print(f"    phase1_data.npz ({os.path.getsize(str(outdir / 'phase1_data.npz'))} bytes)")
    print(f"    experience_atoms_sample.json (up to 1000 atoms)")

    print("\n" + "=" * 60)
    print("Phase 1 Complete!")
    for i in range(len(train_seeds)):
        print(f"  Scene {chr(ord('B')+i)} (seed={train_seeds[i]}): accuracy={accs[i]:.3f}")
    print(f"  Total UTR atoms: {len(system.memory)}")
    print(f"  Segments: {len(builder.segments)}")
    print(f"  Prototypes: {graph.n_prototypes}")
    print(f"  Ready for Phase 2: Transfer to Scene A (seed={base_seed})")
    print("=" * 60)


if __name__ == "__main__":
    main()
