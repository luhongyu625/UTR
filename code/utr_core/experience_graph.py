"""UTR Experience Graph — V3: Multi-level Cross-Environment Structure Experience.

Implements the five-level experience hierarchy from 增强UTR-V3.md:

    1. UTRExperienceAtom      — single-step (g_t, action, g_next, effects)
    2. UTRExperienceSegment    — multi-step patterns from activity trajectory
    3. UTRExperiencePrototype  — clustered experience units in UTR space
    4. UTRExperienceGraph      — prototype nodes + action-labeled edges
    5. Online query system     — g_t → memory prior for new maze exploration

Core claim: UTR defines the *space* in which experience is built, not just
a retrieval key. Experience is constructed from UTR activity trajectories,
not from CSCG clone IDs or raw structural features.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# =====================================================================
# 1. UTR Experience Atom
# =====================================================================

@dataclass
class UTRExperienceAtom:
    """Single-step experience recorded from UTR activity trajectory.

    Captures: "at structural activity state g_t, taking action a_t
    leads to state g_next, with these belief and structure effects."
    """

    # Key: structural UTR activity
    g_t: np.ndarray  # (D,)  current UTR structural activity

    # Action
    a: int  # primitive action index

    # Transition
    g_next: np.ndarray  # (D,)  next UTR structural activity
    delta_g: np.ndarray  # (D,)  g_next - g_t

    # Belief effects (from UTR beliefs, not CSCG exact)
    delta_entropy: float  # H(b_hat) → H(b_next): belief change
    information_gain: float  # reduction in belief entropy

    # Structure effects
    moved: bool  # position changed?
    is_deadend: bool  # did we detect a dead end?
    is_loop: bool  # are we in a loop/cycle?
    is_bottleneck: bool  # did we cross a bottleneck?
    is_new_region: bool  # did we enter a new region?

    # Confidence
    kappa_state: float  # bar_kappa at state t
    confidence: float  # overall experience confidence

    # Source
    env_id: int  # which environment this came from
    traj_id: int  # which trajectory
    t: int  # time index

    @property
    def g_key(self) -> np.ndarray:
        return self.g_t

    @property
    def outcome_vector(self) -> np.ndarray:
        """Scalar outcome features for prototype aggregation."""
        return np.array([
            float(self.moved),
            float(self.is_deadend),
            float(self.is_loop),
            float(self.is_bottleneck),
            float(self.is_new_region),
            self.delta_entropy,
            self.information_gain,
        ], dtype=np.float32)


# =====================================================================
# 2. UTR Experience Segment
# =====================================================================

@dataclass
class UTRExperienceSegment:
    """Multi-step experience pattern extracted from UTR activity trajectory.

    Identified by structural triggers: entropy changes, region discoveries,
    dead-end/loop detection, module transitions.
    """

    start_g: np.ndarray  # (D,)  starting UTR activity
    end_g: np.ndarray  # (D,)  ending UTR activity
    activity_path: List[np.ndarray]  # [(D,), ...]  intermediate g vectors
    action_sequence: List[int]  # [a_1, ..., a_k]

    # Summaries
    delta_g_summary: np.ndarray  # (D,)  end_g - start_g
    delta_entropy: float  # total entropy change
    delta_ambiguity: float  # total ambiguity change

    # Structure effects
    discovered_edges: int
    discovered_regions: int
    event_type: str  # "deadend", "loop", "bottleneck", "new_region", "module_transition"
    confidence: float

    @property
    def g_key(self) -> np.ndarray:
        return self.start_g

    @property
    def length(self) -> int:
        return len(self.action_sequence)


# =====================================================================
# 3. UTR Experience Prototype
# =====================================================================

@dataclass
class UTRExperiencePrototype:
    """Clustered experience prototype in UTR activity space.

    Aggregates similar atoms/segments from potentially multiple
    environments into a reusable structural experience type.

    Examples:
        - "corridor_like: move forward"
        - "branch_point: probe multiple exits"
        - "deadend: backtrack"
        - "loop: take disambiguating action"
    """

    prototype_id: int
    center: np.ndarray  # (D,)  prototype center in UTR space

    # Support statistics
    atom_count: int = 0
    segment_count: int = 0
    source_env_count: int = 0  # how many distinct environments contributed

    # Action model: P(a | prototype) distribution
    action_counts: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))

    # Transition model: expected next prototype per action
    next_proto_counts: Dict[int, Dict[int, int]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(int))
    )

    # Outcome model: expected effects
    expected_outcome: np.ndarray = field(
        default_factory=lambda: np.zeros(7, dtype=np.float32)
    )  # [moved, deadend, loop, bottleneck, new_region, delta_entropy, info_gain]
    outcome_count: int = 0

    # Confidence
    prototype_confidence: float = 0.0  # based on support and cross-env consistency

    def add_atom(self, atom: UTRExperienceAtom, next_proto_id: Optional[int] = None):
        """Aggregate one atom into this prototype."""
        self.atom_count += 1
        self.action_counts[atom.a] += 1.0
        self.expected_outcome += atom.outcome_vector
        self.outcome_count += 1

        if next_proto_id is not None:
            self.next_proto_counts[atom.a][next_proto_id] += 1

    def finalize(self):
        """Compute derived statistics after all atoms are added."""
        if self.outcome_count > 0:
            self.expected_outcome /= self.outcome_count

        # Prototype confidence: base on support count (log scale)
        # Higher support + more diverse sources → higher confidence
        self.prototype_confidence = min(
            1.0,
            np.log(max(self.atom_count, 1)) / np.log(100)
            * (0.5 + 0.5 * min(self.source_env_count / 3.0, 1.0))
        )

    def action_distribution(self) -> np.ndarray:
        """Normalized action distribution."""
        total = self.action_counts.sum()
        if total > 0:
            return self.action_counts / total
        return np.ones(4) / 4

    def next_proto_distribution(self, action: int) -> Dict[int, float]:
        """Normalized next-prototype distribution for a given action."""
        counts = self.next_proto_counts.get(action, {})
        total = sum(counts.values())
        if total > 0:
            return {k: v / total for k, v in counts.items()}
        return {}


# =====================================================================
# 4. UTR Experience Graph
# =====================================================================

@dataclass
class UTRExperienceGraph:
    """Cross-environment structural experience graph.

    Nodes: UTRExperiencePrototype (activity prototypes)
    Edges: action transitions between prototypes with expected effects

    Not a spatial map — a *structural experience* graph:
        "In prototype P, taking action A typically leads to prototype Q
         with expected outcome vector O."
    """

    prototypes: List[UTRExperiencePrototype] = field(default_factory=list)
    n_actions: int = 4
    D: int = 64

    # Pre-built index for fast query
    _centers: Optional[np.ndarray] = None  # (N, D)

    @property
    def n_prototypes(self) -> int:
        return len(self.prototypes)

    # ── Construction ───────────────────────────────────────────

    def build_centers_index(self):
        """Rebuild the prototype center index after modifications."""
        if self.n_prototypes == 0:
            self._centers = None
            return
        self._centers = np.stack([p.center for p in self.prototypes])

    def finalize(self):
        """Finalize all prototypes and build index."""
        for p in self.prototypes:
            p.finalize()
        self.build_centers_index()

    # ── Query ──────────────────────────────────────────────────

    def query(
        self,
        g_query: np.ndarray,
        top_k: int = 5,
        min_similarity: float = 0.3,
    ) -> List[Tuple[int, float, UTRExperiencePrototype]]:
        """Query the experience graph with a structural activity state.

        Returns top-K prototypes with similarity scores.

        Parameters
        ----------
        g_query : (D,)  current UTR structural activity
        top_k : int
        min_similarity : float  below this, prototypes are filtered out

        Returns
        -------
        List of (proto_id, similarity, prototype) tuples, sorted by similarity.
        """
        if self._centers is None or self.n_prototypes == 0:
            return []

        # Cosine similarity with all prototype centers
        g_norm = g_query / (np.linalg.norm(g_query) + 1e-12)
        centers_norm = self._centers / (
            np.linalg.norm(self._centers, axis=1, keepdims=True) + 1e-12
        )
        sims = centers_norm @ g_norm  # (N,)

        # Top-K above threshold
        indices = np.argsort(sims)[::-1]
        results = []
        for i in indices:
            if sims[i] < min_similarity:
                break
            results.append((int(i), float(sims[i]), self.prototypes[i]))
            if len(results) >= top_k:
                break

        return results

    def compute_memory_prior(
        self,
        g_query: np.ndarray,
        top_k: int = 5,
        min_similarity: float = 0.3,
    ) -> Tuple[np.ndarray, Dict]:
        """Compute action prior from experience graph query.

        Returns
        -------
        Q_mem : (A,)  memory prior over actions
        diagnostic : dict  query diagnostic information
        """
        results = self.query(g_query, top_k=top_k, min_similarity=min_similarity)

        if not results:
            return np.zeros(self.n_actions), {"n_matches": 0}

        Q_mem = np.zeros(self.n_actions, dtype=np.float32)
        total_weight = 0.0

        for proto_id, sim, proto in results:
            weight = sim * proto.prototype_confidence
            total_weight += weight
            Q_mem += weight * proto.action_distribution()

        if total_weight > 0:
            Q_mem /= total_weight

        diagnostic = {
            "n_matches": len(results),
            "top_similarity": float(results[0][1]) if results else 0.0,
            "top_proto_id": results[0][0] if results else -1,
            "mean_similarity": float(np.mean([r[1] for r in results])) if results else 0.0,
        }

        return Q_mem, diagnostic


# =====================================================================
# 5. Graph Builder
# =====================================================================

class ExperienceGraphBuilder:
    """Builds UTR Experience Graph from collected atoms.

    Workflow:
        1. Collect UTR experience atoms from multiple environments
        2. Extract multi-step segments (optional, for richer structure)
        3. Cluster atoms by g_t similarity → prototypes
        4. Build graph edges from atom transitions
        5. Finalize prototypes and build query index
    """

    def __init__(self, D: int = 64, n_prototypes: int = 20, seed: int = 42):
        self.D = D
        self.n_prototypes = n_prototypes
        self.rng = np.random.default_rng(seed)
        self.atoms: List[UTRExperienceAtom] = []
        self.segments: List[UTRExperienceSegment] = []
        self.proto_assignments: Optional[np.ndarray] = None  # atom → proto mapping

    # ── Collection ─────────────────────────────────────────────

    def add_atom(self, atom: UTRExperienceAtom):
        self.atoms.append(atom)

    def add_atoms(self, atoms: List[UTRExperienceAtom]):
        self.atoms.extend(atoms)

    # ── Segment Extraction ─────────────────────────────────────

    def extract_segments(
        self,
        window_size: int = 5,
        entropy_threshold: float = 0.3,
    ) -> List[UTRExperienceSegment]:
        """Extract multi-step segments from atom sequences.

        Triggers:
        - Entropy drop: delta_entropy > threshold → informative sequence
        - New region discovered
        - Dead-end or loop detected
        """
        self.segments = []
        atoms = self.atoms
        if len(atoms) < window_size:
            return self.segments

        i = 0
        while i <= len(atoms) - window_size:
            window = atoms[i : i + window_size]

            # Check for entropy drop trigger
            total_entropy_drop = sum(
                max(0, a.delta_entropy) for a in window
            )
            has_new_region = any(a.is_new_region for a in window)
            has_deadend = any(a.is_deadend for a in window)
            has_loop = any(a.is_loop for a in window)
            has_bottleneck = any(a.is_bottleneck for a in window)

            # Determine trigger type
            if has_new_region:
                event_type = "new_region"
            elif has_deadend:
                event_type = "deadend"
            elif has_loop:
                event_type = "loop"
            elif has_bottleneck:
                event_type = "bottleneck"
            elif total_entropy_drop > entropy_threshold:
                event_type = "entropy_drop"
            else:
                i += 1
                continue

            # Build segment
            segment = UTRExperienceSegment(
                start_g=window[0].g_t,
                end_g=window[-1].g_next,
                activity_path=[a.g_t for a in window],
                action_sequence=[a.a for a in window],
                delta_g_summary=window[-1].g_next - window[0].g_t,
                delta_entropy=sum(a.delta_entropy for a in window),
                delta_ambiguity=0.0,  # computed elsewhere
                discovered_edges=sum(1 for a in window if a.moved),
                discovered_regions=sum(1 for a in window if a.is_new_region),
                event_type=event_type,
                confidence=float(np.mean([a.confidence for a in window])),
            )
            self.segments.append(segment)
            i += window_size  # non-overlapping windows

        return self.segments

    # ── Prototype Clustering ───────────────────────────────────

    def build_prototypes(
        self,
        n_prototypes: Optional[int] = None,
    ) -> List[UTRExperiencePrototype]:
        """Cluster atoms by structural activity similarity into prototypes.

        Uses simple K-means on g_t vectors (small D, few points).
        For larger datasets, consider online clustering or hierarchical.
        """
        if n_prototypes is not None:
            self.n_prototypes = n_prototypes

        if len(self.atoms) == 0:
            return []

        # Stack all g_t vectors
        g_vectors = np.stack([a.g_t for a in self.atoms])  # (N, D)

        # K-means clustering
        n_clusters = min(self.n_prototypes, len(self.atoms))
        self.proto_assignments = self._kmeans(g_vectors, n_clusters)

        # Build prototypes
        prototypes = []
        for p_id in range(n_clusters):
            mask = self.proto_assignments == p_id
            cluster_atoms = [self.atoms[i] for i in range(len(self.atoms)) if mask[i]]
            if not cluster_atoms:
                continue

            center = np.mean([a.g_t for a in cluster_atoms], axis=0)
            proto = UTRExperiencePrototype(prototype_id=p_id, center=center)

            # Count source environments
            source_envs = set(a.env_id for a in cluster_atoms)
            proto.source_env_count = len(source_envs)

            # Aggregate atoms
            for i, atom in enumerate(self.atoms):
                if not mask[i]:
                    continue
                # Find next atom's prototype (if same trajectory)
                next_pid = None
                if i + 1 < len(self.atoms):
                    next_mask = self.proto_assignments[i + 1]
                    next_pid = int(next_mask)
                proto.add_atom(atom, next_pid)

            proto.finalize()
            prototypes.append(proto)

        return prototypes

    def build_graph(self) -> UTRExperienceGraph:
        """Build the complete experience graph."""
        prototypes = self.build_prototypes()
        graph = UTRExperienceGraph(
            prototypes=prototypes,
            n_actions=4,
            D=self.D,
        )
        graph.finalize()
        return graph

    # ── K-means helper ─────────────────────────────────────────

    def _kmeans(self, data: np.ndarray, k: int, max_iter: int = 50) -> np.ndarray:
        """Simple K-means clustering."""
        N = data.shape[0]
        if k >= N:
            return np.arange(N, dtype=np.int64)

        # Initialize centroids: k-means++ style
        centroids = [data[self.rng.integers(N)]]
        for _ in range(1, k):
            dists = np.min([
                np.sum((data - c) ** 2, axis=1) for c in centroids
            ], axis=0)
            probs = dists / (dists.sum() + 1e-12)
            centroids.append(data[self.rng.choice(N, p=probs)])
        centroids = np.stack(centroids)

        assignments = np.zeros(N, dtype=np.int64)
        for _ in range(max_iter):
            # Assign
            dists = np.zeros((N, k))
            for j in range(k):
                dists[:, j] = np.sum((data - centroids[j]) ** 2, axis=1)
            new_assignments = np.argmin(dists, axis=1)

            # Update
            for j in range(k):
                mask = new_assignments == j
                if mask.sum() > 0:
                    centroids[j] = data[mask].mean(axis=0)

            if np.array_equal(assignments, new_assignments):
                break
            assignments = new_assignments

        return assignments


# =====================================================================
# 6. Confidence-Gated Action Selector (for Phase 2 online query)
# =====================================================================

def compute_memory_reliability(
    bar_kappa: float,
    retrieval_similarity: float,
    similarity_threshold: float = 0.3,
) -> float:
    """Compute continuous memory reliability for action mixing.

    reliability = kappa_gate * retrieval_gate

    Both gates are continuous [0, 1]:
    - kappa_gate: structural confidence
    - retrieval_gate: query match quality
    """
    # Structural confidence gate
    kappa_gate = np.clip((bar_kappa - 0.15) / 0.50, 0.0, 1.0)

    # Retrieval quality gate
    retrieval_gate = np.clip(
        (retrieval_similarity - similarity_threshold) / (1.0 - similarity_threshold),
        0.0, 1.0
    )

    return float(kappa_gate * retrieval_gate)


def select_action_guided(
    g_query: np.ndarray,
    bar_kappa: float,
    experience_graph: UTRExperienceGraph,
    info_gains: np.ndarray,
    novelty_scores: np.ndarray,
    goal_values: Optional[np.ndarray] = None,
    lambda_ig: float = 0.3,
    lambda_novelty: float = 0.5,
    lambda_mem: float = 1.0,
    lambda_goal: float = 0.0,
    top_k: int = 5,
    min_similarity: float = 0.3,
) -> Tuple[int, Dict]:
    """Confidence-gated action selection with experience graph guidance.

    V3 design: experience graph provides memory_prior(a | g_t).
    Local signals (IG, novelty, goal) are environment-specific.
    Confidence gates (kappa, retrieval quality) modulate memory strength.
    """
    n_actions = len(info_gains)

    # Query experience graph
    Q_mem, query_diag = experience_graph.compute_memory_prior(
        g_query, top_k=top_k, min_similarity=min_similarity
    )
    retrieval_sim = query_diag.get("top_similarity", 0.0)

    # Compute memory reliability (double gate)
    mu = compute_memory_reliability(bar_kappa, retrieval_sim, min_similarity)

    # Weighted action scores
    scores = np.zeros(n_actions, dtype=np.float64)
    scores += lambda_ig * np.asarray(info_gains, dtype=np.float64)
    scores += lambda_novelty * np.asarray(novelty_scores, dtype=np.float64)
    if mu > 1e-6:
        scores += lambda_mem * mu * np.asarray(Q_mem, dtype=np.float64)
    if goal_values is not None:
        scores += lambda_goal * np.asarray(goal_values, dtype=np.float64)

    action = int(np.argmax(scores)) if scores.max() > 0 else np.random.randint(n_actions)

    diagnostic = {
        "action": action,
        "scores": scores.tolist(),
        "mu": float(mu),
        "bar_kappa": float(bar_kappa),
        "retrieval_sim": float(retrieval_sim),
        "Q_mem": Q_mem.tolist(),
        "n_proto_matches": query_diag.get("n_matches", 0),
    }

    return action, diagnostic


# =====================================================================
# 7. V3 Decomposed Confidence & Progressive Stage Control
# =====================================================================

@dataclass
class DecomposedConfidence:
    """Four-component structural confidence (V3 §7.2).

    Different structural features become reliable at different rates:
    - local: fastest (few observations needed)
    - multi: moderate (need exploration)
    - module: slow (need local graph formation)
    - hierarchical: slowest (need global structure)
    """
    kappa_local: float = 0.0
    kappa_multi: float = 0.0
    kappa_module: float = 0.0
    kappa_hier: float = 0.0

    @property
    def bar_kappa(self) -> float:
        return self.kappa_local  # primary gate uses local

    def as_dict(self) -> Dict[str, float]:
        return {
            "local": self.kappa_local,
            "multi": self.kappa_multi,
            "module": self.kappa_module,
            "hier": self.kappa_hier,
        }


@dataclass
class ProgressiveStageController:
    """V3 three-stage progressive strategy (V3 §10).

    Uses hysteresis to prevent threshold jitter.
    """
    current_stage: int = 0  # 0=cold, 1=local, 2=multi, 3=module/hier

    # Pre-registered thresholds (not tuned on test mazes)
    ENTRY_LOCAL: float = 0.35
    EXIT_LOCAL: float = 0.25
    ENTRY_MULTI_LOCAL: float = 0.65
    ENTRY_MULTI_MULTI: float = 0.50
    EXIT_MULTI_LOCAL: float = 0.55
    EXIT_MULTI_MULTI: float = 0.40
    ENTRY_MODULE: float = 0.50
    ENTRY_HIER: float = 0.50
    EXIT_MODULE: float = 0.40
    EXIT_HIER: float = 0.40

    def update(self, kappa: DecomposedConfidence):
        """Update stage based on decomposed confidence."""
        if self.current_stage == 0:
            if kappa.kappa_local >= self.ENTRY_LOCAL:
                self.current_stage = 1
        elif self.current_stage == 1:
            if kappa.kappa_local < self.EXIT_LOCAL:
                self.current_stage = 0
            elif (kappa.kappa_local >= self.ENTRY_MULTI_LOCAL and
                  kappa.kappa_multi >= self.ENTRY_MULTI_MULTI):
                self.current_stage = 2
        elif self.current_stage == 2:
            if (kappa.kappa_local < self.EXIT_MULTI_LOCAL or
                kappa.kappa_multi < self.EXIT_MULTI_MULTI):
                self.current_stage = 1
            elif (kappa.kappa_module >= self.ENTRY_MODULE or
                  kappa.kappa_hier >= self.ENTRY_HIER):
                self.current_stage = 3
        elif self.current_stage == 3:
            if (kappa.kappa_module < self.EXIT_MODULE and
                kappa.kappa_hier < self.EXIT_HIER):
                self.current_stage = 2

    def memory_weight(self, kappa: DecomposedConfidence) -> float:
        """Continuous memory weight based on current stage and confidence."""
        if self.current_stage == 0:
            return max(0.0, min(1.0, (kappa.kappa_local - 0.15) / 0.50))
        elif self.current_stage == 1:
            return 0.3 + 0.4 * min(1.0, (kappa.kappa_local - 0.35) / 0.30)
        elif self.current_stage == 2:
            return 0.5 + 0.3 * min(1.0, max(
                (kappa.kappa_local - 0.50) / 0.50,
                (kappa.kappa_multi - 0.40) / 0.60))
        else:  # stage 3
            return 0.7 + 0.3 * min(1.0, max(
                (kappa.kappa_module - 0.40) / 0.60,
                (kappa.kappa_hier - 0.40) / 0.60))


def make_low_threshold_controller() -> ProgressiveStageController:
    """Diagnostic low-threshold controller (V3 §10 low-threshold control)."""
    ctrl = ProgressiveStageController()
    ctrl.ENTRY_LOCAL = 0.10
    ctrl.EXIT_LOCAL = 0.05
    ctrl.ENTRY_MULTI_LOCAL = 0.30
    ctrl.ENTRY_MULTI_MULTI = 0.20
    ctrl.EXIT_MULTI_LOCAL = 0.20
    ctrl.EXIT_MULTI_MULTI = 0.10
    ctrl.ENTRY_MODULE = 0.20
    ctrl.ENTRY_HIER = 0.20
    ctrl.EXIT_MODULE = 0.10
    ctrl.EXIT_HIER = 0.10
    return ctrl
