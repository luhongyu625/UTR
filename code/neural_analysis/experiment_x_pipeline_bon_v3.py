#!/usr/bin/env python3
"""Experiment X Pipeline v4 -- Bon + UTR intermediates.

This pipeline processes hippocampal spike-train data from the hc-6/Bon dataset
and applies the CSCG-UTR (Clone-Structured Covariate HMM + Universal Trace
Recovery) inference framework to neural population activity.  The goal is to
extract three aligned signals at the spike-bin rate:

  r_t  -- binned spike counts (N_neurons x T_bins)
  b_t  -- CSCG clone posteriors (K x T_bins)
  h_t  -- UTR complex activity vectors (D x T_bins)

These signals allow downstream analysis to compute, on the fly, the
decomposition of neural activity into belief-driven (bd_t), belief-predictive
(bp_t), and history-predictive (hp_t) components.

Pipeline overview
-----------------
  1. Load spike times from Bon .mat files (one file per session/day).
  2. Load behavioral data: position, linearized coordinates, track identity.
  3. Bin spike counts at 250 ms resolution (aligned to behavioral timestamps).
  4. Discretize linearized position into observation symbols (track x bin).
  5. Derive 9-direction actions from smoothed velocity (8 directions + stationary).
  6. Train a CSCG model on the observation-action sequences.
  7. Run the UTR encode-decode-transition loop to produce h_t.
  8. Align all signals (r_t, b_t, h_t) to common spike-bin timestamps.
  9. Save all signals plus CSCG parameters (T, pi) and RFF codes (phi, ro) to
     a compressed .npz file for downstream analysis.

Changes from v3:
  - Save phi/ro (RFF codes), T/pi (CSCG params) in npz
  - Save obs_aligned, actions_aligned at spike bin rate
"""

import math, sys, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import scipy.io

# ─── Paths ────────────────────────────────────────────────────────
DATA_DIR = Path("./neural_data/hc-6/data/Bon")
UTR_DIR  = Path(".")
OUT_DIR  = Path("./experiment_x_outputs/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(UTR_DIR / "experiment1_cscg_baseline_package"))
from experiment1_cscg_baseline import ActionClonedHMM

EPS = 1e-12; SEED = 42


# ═══════════════════════════════════════════════════════════════════
# DATA LOADING (same as v3)
# ═══════════════════════════════════════════════════════════════════

def load_spike_times(session_ids):
    """Load spike timestamps for all neurons across multiple recording sessions.

    Reads Bon-format .mat files (bonspikes{sid:02d}.mat) and extracts spike
    timestamps for every tetrode-unit combination.  Neurons are identified by
    the tuple (epoch, tetrode, unit).  Spikes from the same neuron across
    epochs are concatenated and sorted.

    The .mat file structure is deeply nested:
      spikes[sid] -> epochs -> tetrodes -> units -> cells -> data (spike times)

    Args:
        session_ids: Iterable of session/day indices (1-based) to load.

    Returns:
        List of 1-D float64 arrays, one per active neuron, each containing
        sorted spike timestamps in seconds.  Neurons with fewer than 10 spikes
        are discarded as inactive.
    """
    all_spikes = defaultdict(list)
    for sid in session_ids:
        f = DATA_DIR / f"bonspikes{sid:02d}.mat"
        if not f.exists(): continue
        d = scipy.io.loadmat(str(f), struct_as_record=False)
        day_data = d['spikes'][0, sid-1]
        # Iterate over epochs (e) and tetrodes (t) within each session
        for e in range(day_data.shape[1]):
            ed = day_data[0, e]
            if ed.size == 0 or ed.shape[1] == 0: continue
            for t in range(ed.shape[1]):
                tet = ed[0, t]
                for u in range(tet.shape[1]):
                    unit = tet[0, u]
                    # Extract the cell struct; skip empty entries
                    cell = unit[0, 0] if unit.shape[1] > 0 else None
                    if cell is None: continue
                    if not hasattr(cell, '_fieldnames'): continue
                    sd = getattr(cell, 'data', None)
                    if sd is not None and sd.size > 0:
                        times = sd[:, 0].astype(np.float64).ravel()
                        all_spikes[(e, t, u)].append(times)

    # Combine spikes from the same neuron across epochs
    spike_times = []
    for key in sorted(all_spikes):
        combined = np.concatenate(all_spikes[key])
        combined.sort()
        # Discard neurons with very few spikes (likely noise or inactive units)
        if len(combined) > 10:
            spike_times.append(combined)

    N = len(spike_times)
    total = sum(len(s) for s in spike_times)
    print(f"  {N} active neurons, {total:,} total spikes")
    return spike_times


def load_task_and_position(session_ids):
    """Load behavioral position and task structure data from Bon .mat files.

    Reads position files (bonpos{sid:02d}.mat) and task files
    (bontask{sid:02d}.mat) for each session.  For each run epoch (excluding
    sleep), extracts:
      - Timestamp (from position data)
      - Track ID (0 = Track A, 1 = Track B, from task description)
      - Linearized coordinate (1-D position along the track)
      - X, Y position (from position data)
      - Global epoch counter

    Sleep epochs are identified by the task type field and excluded.

    Args:
        session_ids: Iterable of session/day indices (1-based) to load.

    Returns:
        (N, 6) float64 array with columns:
        [timestamp, track_id, linearized_coord, x, y, epoch_id],
        sorted by timestamp.
    """
    all_data = []
    epoch_counter = 0
    for sid in session_ids:
        # --- Load position data ---
        pf = DATA_DIR / f"bonpos{sid:02d}.mat"
        if not pf.exists(): continue
        pd = scipy.io.loadmat(str(pf))
        if pd['pos'].shape[1] < sid: continue
        pos_day = pd['pos'][0, sid-1]

        # --- Load task data ---
        tf = DATA_DIR / f"bontask{sid:02d}.mat"
        if not tf.exists(): continue
        td = scipy.io.loadmat(str(tf))
        if td['task'].shape[1] < sid: continue
        task_day = td['task'][0, sid-1]

        # Process each epoch (run segment) within the session
        n_epochs = min(pos_day.shape[1], task_day.shape[1])
        for e in range(n_epochs):
            pe = pos_day[0, e]
            if pe.size == 0 or not pe.dtype.names: continue
            pos_data = pe['data'][0, 0]  # structured array with x, y, timestamps

            te = task_day[0, e]
            if te.size == 0 or te.shape[1] == 0: continue
            inner = te[0, 0]
            if not hasattr(inner, 'dtype') or not inner.dtype.names: continue
            ttype = str(inner['type'][0]) if 'type' in inner.dtype.names else '?'
            # Skip sleep epochs -- only keep active running sessions
            if 'sleep' in ttype.lower(): continue

            # Determine track identity from the task description field
            desc = str(inner['description'][0]) if 'description' in inner.dtype.names else '?'
            track_id = 0 if 'A' in desc else 1

            # Extract linearized coordinates for the active track
            # The linearcoord field contains two tracks (A and B); select the
            # one matching track_id and collapse to 1-D by taking the max
            # across the spatial dimension.
            lc = inner['linearcoord'] if 'linearcoord' in inner.dtype.names else None
            if lc is None or lc.shape[1] < 2: continue

            n_task = lc[0, 0].shape[2]
            N = min(n_task, pos_data.shape[0])

            lc_a = lc[0, 0][:, :, :N]    # Track A linearized coords
            lc_b = lc[0, 1][:, :, :N]    # Track B linearized coords
            lc_active = lc_a if track_id == 0 else lc_b
            # Collapse multi-dimensional linearcoord to 1-D by taking the max
            lc_1d = np.max(lc_active.reshape(-1, N), axis=0)

            # Assemble the epoch data: [time, track, lin_coord, x, y, epoch_id]
            epoch_data = np.column_stack([
                pos_data[:N, 0], np.full(N, track_id),
                lc_1d, pos_data[:N, 1], pos_data[:N, 2],
                np.full(N, epoch_counter)
            ])
            all_data.append(epoch_data)
            epoch_counter += 1

    combined = np.concatenate(all_data)
    # Sort by timestamp to ensure chronological ordering
    combined = combined[np.argsort(combined[:, 0])]
    n_track_a = (combined[:, 1] == 0).sum()
    n_track_b = (combined[:, 1] == 1).sum()
    print(f"  {epoch_counter} run epochs, {len(combined):,} samples")
    print(f"  TrackA: {n_track_a:,}, TrackB: {n_track_b:,}")
    return combined


# ═══════════════════════════════════════════════════════════════════
# SPIKE BINNING + OBS / ACTION
# ═══════════════════════════════════════════════════════════════════

def bin_spikes(spike_times, t_start, t_end, bin_w=0.250):
    """Bin spike timestamps into a count matrix at fixed temporal resolution.

    Creates uniform time bins of width ``bin_w`` seconds spanning
    [t_start, t_end], then counts the number of spikes from each neuron
    falling into each bin.  This converts the irregular spike-timing
    representation into a regular rate matrix suitable for CSCG-UTR analysis.

    Args:
        spike_times: List of 1-D arrays, each containing sorted spike
            timestamps (in seconds) for one neuron.
        t_start: Start time of the binning window (seconds).
        t_end: End time of the binning window (seconds).
        bin_w: Bin width in seconds (default 250 ms, typical for hippocampal
            place-cell analysis).

    Returns:
        Tuple of (r, tc) where:
          r  -- (N_bins, N_neurons) float32 count matrix
          tc -- (N_bins,) float64 array of bin center times
    """
    bins = np.arange(t_start, t_end + bin_w, bin_w)
    N = len(bins) - 1; M = len(spike_times)
    r = np.zeros((N, M), dtype=np.float32)
    # Bin center times are used for alignment with behavioral data
    tc = (bins[:-1] + bins[1:]) / 2
    for ni, st in enumerate(spike_times):
        if len(st): r[:, ni], _ = np.histogram(st, bins=bins)
    print(f"  r_t: {r.shape}, {r.sum():.0f} events")
    return r, tc


def make_observations(data, n_lc_bins=40):
    """Discretize linearized position into observation symbols for CSCG.

    The linearized coordinate (1-D position along the track) is binned into
    ``n_lc_bins`` discrete levels.  Combined with the track ID, this produces
    a unique observation symbol for each (track, position-bin) pair:

        obs = track_id * n_lc_bins + lc_bin_index

    These observation symbols serve as the input to the CSCG model.  Aliasing
    occurs when different physical locations map to the same observation
    (e.g., same position bin on the same track but in different contexts).

    Args:
        data: (N, 6) behavioral data array (column 1 = track_id, column 2 = lin_coord).
        n_lc_bins: Number of position bins per track (default 40).

    Returns:
        Tuple of (obs, lc_bins) where obs is an (N,) int64 array of
        observation symbol IDs and lc_bins are the bin edges used.
    """
    lc = data[:, 2]
    track_id = data[:, 1].astype(np.int64)
    # Bin edges for linearized coordinate (empirically chosen range 60-230)
    lc_bins = np.linspace(60, 230, n_lc_bins + 1)
    lc_idx = np.clip(np.digitize(lc, lc_bins) - 1, 0, n_lc_bins - 1)
    # Encode track and position into a single observation symbol
    obs = track_id * n_lc_bins + lc_idx
    n_tracks = int(track_id.max() + 1)
    print(f"  Obs: {n_tracks} tracks x {n_lc_bins} bins = {n_tracks * n_lc_bins} obs IDs")
    return obs.astype(np.int64), lc_bins


def derive_actions_8dir(data, smooth_window=5):
    """Derive 9-class action labels from smoothed animal velocity.

    Actions are discretized into 8 directional bins (every 45 degrees) plus
    a "stationary" class (action 0) for low-speed time steps.  Velocity is
    estimated from smoothed X-Y position differences.

    The smoothing window reduces noise in the position tracking signal before
    computing velocity.  A speed threshold (max of 0.5 and the 20th percentile
    of observed speeds) separates movement from rest.

    Args:
        data: (N, 6) behavioral data array (columns 3-4 = x, y position).
        smooth_window: Window size for uniform smoothing filter (default 5).

    Returns:
        Tuple of (actions, n_actions) where actions is an (N,) int64 array
        with values 0-8 (0=stationary, 1-8=directional bins), and n_actions=9.
    """
    from scipy.ndimage import uniform_filter1d
    # Smooth position to reduce tracking noise before computing velocity
    xs = uniform_filter1d(data[:, 3], smooth_window)
    ys = uniform_filter1d(data[:, 4], smooth_window)
    dx = np.diff(xs, prepend=xs[0]); dy = np.diff(ys, prepend=ys[0])
    speed = np.sqrt(dx**2 + dy**2)
    # Speed threshold: separates actual movement from tracking jitter
    thresh = max(0.5, np.percentile(speed, 20))
    actions = np.zeros(len(data), dtype=np.int64)
    for i in range(len(data)):
        if speed[i] < thresh:
            actions[i] = 0  # stationary
            continue
        # Compute movement angle and discretize into 8 bins of 45 degrees each
        angle = np.arctan2(dy[i], dx[i])
        bin_idx = int(np.floor((angle + np.pi + np.pi/8) / (np.pi/4))) % 8
        actions[i] = bin_idx + 1  # directional actions are 1-8
    print(f"  Actions: 9 classes, stationary={100*(actions==0).mean():.0f}%")
    return actions, 9


# ═══════════════════════════════════════════════════════════════════
# CSCG
# ═══════════════════════════════════════════════════════════════════

def train_cscg(obs, actions, epoch_ids, n_actions, K=8, n_iter=60):
    """Train a CSCG (Action-Cloned HMM) on neural observation-action sequences.

    The CSCG learns to clone states that share the same observation but differ
    in their transition context, resolving observation aliasing through
    temporal inference.  Training is performed per-epoch (each epoch is a
    continuous run segment).

    After training, the forward filter is run on the full concatenated
    sequence to produce ground-truth clone posteriors b_t.

    Args:
        obs: (N,) int64 array of observation symbol IDs.
        actions: (N,) int64 array of action labels (0-8).
        epoch_ids: (N,) array of epoch identifiers (for splitting sequences).
        n_actions: Number of discrete action classes (9 for 8-direction + stationary).
        K: Number of clones per observation symbol (default 8).
        n_iter: Number of EM iterations (default 60).

    Returns:
        Tuple of (model, b_t) where model is the trained ActionClonedHMM and
        b_t is the (N, K) array of forward-filtered clone posteriors.
    """
    n_obs = int(obs.max() + 1)
    model = ActionClonedHMM(n_obs, n_actions, K, seed=SEED)
    # Build training sequences: each epoch is a separate (obs, actions) pair
    train_data = []
    for eid in np.unique(epoch_ids):
        mask = epoch_ids == eid; o = obs[mask]; a = actions[mask]
        if len(o) >= 3: train_data.append((o.astype(np.int64), a.astype(np.int64)))
    print(f"  CSCG: {len(train_data)} epochs, O={n_obs}, A={n_actions}, K={K}, N={n_obs*K}")
    model.fit(train_data, n_iter=n_iter)
    # Run forward filter on the full concatenated sequence to get posteriors
    b_t = explicit_filter_batch(model, obs.reshape(1, -1), actions.reshape(1, -1))
    return model, b_t[0]


def explicit_filter_batch(model, obs, actions):
    """Run the CSCG forward filter on a batch of observation-action sequences.

    This implements the forward algorithm for the Action-Cloned HMM, computing
    the posterior probability over K clones at each time step, conditioned on
    the full observation and action history up to that point.

    The filter is vectorized over the batch dimension but iterates over time
    steps and observation/action pairs.  At each step, the belief is updated
    by applying the observation-conditioned transition matrix:
        B[t+1] = normalise(B[t] @ T[a, o, :, o', :])
    where the transition is conditioned on the action a, current observation o,
    and next observation o'.

    Args:
        model: Trained ActionClonedHMM with attributes O, A, K, pi, T.
        obs: (N, T) int64 array of observation sequences.
        actions: (N, T-1) int64 array of action sequences.

    Returns:
        (N, T, K) float64 array of forward-filtered clone posteriors.
    """
    N, T = obs.shape; K = model.K
    B = np.zeros((N, T, K), dtype=np.float64)
    # Initialise: use the observation-conditioned prior pi[o]
    for o in range(model.O):
        idx = np.where(obs[:, 0] == o)[0]
        if idx.size: B[idx, 0] = model.pi[o]
    # Forward pass: transition beliefs using the action-conditioned transition matrix
    for t in range(T - 1):
        for a in range(model.A):
            ma = actions[:, t] == a
            if not ma.any(): continue
            for o in range(model.O):
                mo = ma & (obs[:, t] == o)
                if not mo.any(): continue
                for op in range(model.O):
                    ix = np.where(mo & (obs[:, t + 1] == op))[0]
                    if ix.size == 0: continue
                    # Apply transition: B[t] @ T[a, o, :, op, :] then normalise
                    B[ix, t + 1] = _norm(B[ix, t] @ model.T[a, o, :, op, :])
    return B


def _norm(x):
    """Normalise each row of a matrix to sum to 1 (probability simplex).

    Rows with zero total mass are left as uniform distributions to avoid
    division by zero.

    Args:
        x: (N, K) array of non-negative values.

    Returns:
        (N, K) array with each row summing to 1, clipped to [0, 1].
    """
    s = x.sum(1, keepdims=True); s[s < EPS] = 1.0
    return np.clip(x / s, 0, 1)


# ═══════════════════════════════════════════════════════════════════
# UTR
# ═══════════════════════════════════════════════════════════════════

def make_rff_codes(rng, O, K, D, lm, ls, es, rl):
    """Generate Random Fourier Feature (RFF) codebook and ridge operators.

    Creates the RFF codebook phi and pre-computes the ridge-regularised
    inverse Gram matrices ro for each observation symbol.  These are the
    core components of the UTR encoding-decoding pipeline.

    Args:
        rng: NumPy random generator.
        O: Number of observation symbols.
        K: Number of clones per observation.
        D: Complex activity dimension (RFF dimension).
        lm: Latent embedding dimension.
        ls: RFF lengthscale (kernel bandwidth parameter).
        es: Embedding scale (std of Gaussian clone embeddings).
        rl: Ridge regularisation lambda for Gram inversion.

    Returns:
        Tuple of (phi, gr, ro) where:
          phi -- (O, K, D) complex RFF codebook
          gr  -- (O, K, K) complex Gram matrices (phi^H phi per observation)
          ro  -- (O, K, K) complex ridge-regularised inverse Gram matrices
    """
    # Generate clone embeddings in latent space and RFF frequency vectors
    emb = rng.normal(0, es, size=(O, K, lm))
    om  = rng.normal(0, 1/ls, size=(D, lm))
    # Compute RFF codebook: phi = exp(i * emb @ omega^T) / sqrt(D)
    ph  = np.einsum("okm,dm->okd", emb, om)
    phi = np.exp(1j * ph) / math.sqrt(D)
    # Gram matrix: G = phi^H phi (K x K per observation)
    gr  = np.einsum("okd,old->okl", np.conjugate(phi), phi)
    # Ridge-regularised inverse: ro = (G + lambda*I)^{-1}
    ro  = np.zeros_like(gr)
    eye = np.eye(K, dtype=gr.dtype)
    for o in range(O):
        lhs = gr[o] + rl * eye
        try:    ro[o] = np.linalg.inv(lhs)
        except: ro[o] = np.linalg.pinv(lhs)  # fallback to pseudo-inverse
    return phi, gr, ro


def encode_by_obs(phi, ot, Bt):
    """Encode clone beliefs into the complex activity vector (UTR encode step).

    For each observation symbol o, encodes the K-dimensional clone posterior
    into a D-dimensional complex activity vector by matrix multiplication
    with the RFF codebook: H = B @ phi[o].

    Args:
        phi: (O, K, D) RFF codebook.
        ot: (N,) int64 array of observation symbol IDs.
        Bt: (N, K) clone posterior vectors.

    Returns:
        (N, D) complex128 activity vectors.
    """
    N = ot.shape[0]; D = phi.shape[2]
    H = np.zeros((N, D), dtype=np.complex128)
    # Group by observation to enable batched matrix multiplication
    for o in np.unique(ot): ix = np.where(ot == o)[0]; H[ix] = Bt[ix] @ phi[int(o)]
    return H


def decode_by_obs(phi, ro, ot, H):
    """Decode clone beliefs from the complex activity vector (UTR decode step).

    For each observation symbol o, recovers the K-dimensional clone posterior
    from the D-dimensional activity vector using the ridge-regularised Gram
    inverse: B = normalise(real(H @ phi[o]^H @ ro[o]^T)).

    Args:
        phi: (O, K, D) RFF codebook.
        ro: (O, K, K) ridge-regularised inverse Gram matrices.
        ot: (N,) int64 array of observation symbol IDs.
        H: (N, D) complex activity vectors.

    Returns:
        (N, K) float64 clone posterior vectors (normalised to sum to 1).
    """
    N = ot.shape[0]; K = phi.shape[1]; B = np.zeros((N, K), dtype=np.float64)
    for o in np.unique(ot):
        ix = np.where(ot == o)[0]; sc = H[ix] @ np.conjugate(phi[int(o)]).T
        B[ix] = _norm(np.real(sc @ ro[int(o)].T))
    return B


def transition_by_obs_action(model, ot, at, on, Bt):
    """Apply the CSCG transition model to propagate clone beliefs forward.

    Uses the action-conditioned, observation-gated transition matrix to
    advance clone beliefs from time t to t+1:
        B[t+1] = normalise(B[t] @ T[a, o, :, o', :])

    Args:
        model: Trained ActionClonedHMM with transition matrix T.
        ot: (N,) int64 current observation symbols.
        at: (N,) int64 action labels.
        on: (N,) int64 next observation symbols.
        Bt: (N, K) current clone beliefs.

    Returns:
        (N, K) float64 next-step clone beliefs (normalised).
    """
    N, K = Bt.shape; Bn = np.zeros((N, K), dtype=np.float64)
    # Group by (action, current_obs, next_obs) for batched transitions
    for a in np.unique(at):
        ma = at == a
        for o in np.unique(ot[ma]):
            mo = ma & (ot == o)
            for op in np.unique(on[mo]):
                ix = np.where(mo & (on == op))[0]
                if ix.size == 0: continue
                Bn[ix] = _norm(Bt[ix] @ model.T[int(a), int(o), :, int(op), :])
    return Bn


def run_utr(model, obs, act, bref, phi, ro, D):
    """Run the full UTR encode-decode-transition loop on a single sequence.

    This implements the core UTR inference pipeline on neural data:
      1. Encode the initial CSCG posterior into the activity vector H[0].
      2. At each step: decode H -> clone beliefs, transition beliefs forward,
         re-encode into the next activity vector.

    The result is a sequence of D-dimensional complex activity vectors h_t
    that compress the full belief history into a low-dimensional representation.

    Args:
        model: Trained ActionClonedHMM (provides transition matrices).
        obs: (T,) int64 observation sequence.
        act: (T-1,) int64 action sequence.
        bref: (T, K) CSCG ground-truth posteriors (for oracle initialisation).
        phi: (O, K, D) RFF codebook.
        ro: (O, K, K) ridge-regularised inverse Gram matrices.
        D: Complex activity dimension.

    Returns:
        (T+1, D) complex128 array of activity vectors h_t.
    """
    T = len(obs) - 1; H = np.zeros((T + 1, D), dtype=np.complex128)
    # Oracle initialisation: encode the true CSCG posterior at t=0
    H[0] = encode_by_obs(phi, obs[:1], bref[:1])
    for t in range(T):
        # Step 1: Decode activity -> clone beliefs via Gram-ridge inversion
        bh = decode_by_obs(phi, ro, obs[t:t+1], H[t:t+1])
        # Step 2: Transition clone beliefs forward using CSCG dynamics
        bn = transition_by_obs_action(model, obs[t:t+1], act[t:t+1], obs[t+1:t+2], bh)
        # Step 3: Re-encode transitioned beliefs into the activity vector
        H[t + 1] = encode_by_obs(phi, obs[t+1:t+2], bn)
    return H


def align(rt, tb, bt, ht, data):
    """Align neural rates, CSCG posteriors, and UTR activities to spike-bin times.

    The spike-bin rate and the behavioral/CSCG/UTR signals may have different
    temporal resolutions.  This function aligns them by finding, for each
    spike-bin center time, the nearest behavioral timestamp and copying the
    corresponding b_t and h_t values.

    Args:
        rt: (N_bins, N_neurons) binned spike counts.
        tb: (N_bins,) spike-bin center times.
        bt: (N_behavioral, K) CSCG clone posteriors at behavioral rate.
        ht: (N_behavioral, D) UTR activity vectors at behavioral rate.
        data: (N_behavioral, 6) behavioral data array (column 0 = timestamps).

    Returns:
        Tuple of (rt, ba, ha) where ba and ha are aligned to the spike-bin rate.
    """
    pt = data[:, 0]; T = len(tb)
    ba = np.zeros((T, bt.shape[1])); ha = np.zeros((T, ht.shape[1]), dtype=np.complex128)
    for i, t in enumerate(tb):
        # Find the nearest behavioral timestamp to the spike-bin center
        j = min(np.searchsorted(pt, t), len(bt) - 1)
        ba[i] = bt[j]; ha[i] = ht[j]
    return rt, ba, ha


def align_discrete(data, obs, actions, t_bins):
    """Align observation and action labels from position rate to spike bin rate.

    The behavioral data is sampled at the position-tracking rate, which may
    differ from the spike-binning rate.  This function maps each spike-bin
    center time to the nearest behavioral sample and copies the corresponding
    observation and action labels.

    Args:
        data: (N_behavioral, 6) behavioral data array (column 0 = timestamps).
        obs: (N_behavioral,) int64 observation symbols at behavioral rate.
        actions: (N_behavioral,) int64 action labels at behavioral rate.
        t_bins: (N_bins,) spike-bin center times to align to.

    Returns:
        Tuple of (obs_a, act_a) -- (N_bins,) int64 arrays of observation and
        action labels aligned to the spike-bin rate.
    """
    pt = data[:, 0]
    obs_a = np.zeros(len(t_bins), dtype=np.int64)
    act_a = np.zeros(len(t_bins), dtype=np.int64)
    for i, t in enumerate(t_bins):
        j = min(np.searchsorted(pt, t), len(data) - 1)
        obs_a[i] = obs[j]
        act_a[i] = actions[j]
    return obs_a, act_a


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    """Execute the full Bon + CSCG-UTR neural data processing pipeline.

    Orchestrates the end-to-end pipeline that converts raw hippocampal
    spike-train recordings (hc-6/Bon dataset) into three temporally aligned
    signal streams at a uniform 250 ms bin resolution:

      1. r_t -- binned spike counts (population vector per time bin)
      2. b_t -- CSCG clone posteriors (belief over latent states)
      3. h_t -- UTR complex activity vectors (compressed belief history)

    The pipeline also saves CSCG transition parameters (T, pi) and RFF
    codebook components (phi, ro) so that downstream analyses can
    reconstruct the UTR encode-decode-transition cycle on the fly.

    Key configuration parameters:
      - SESSIONS:  Bon recording days 3-10 (multi-day concatenation).
      - BIN_W:     Spike bin width in seconds (250 ms, standard for
                   hippocampal place-cell analysis).
      - N_LC:      Number of linearized-position bins per track (200),
                   controlling observation symbol granularity.
      - K:         Number of CSCG clones per observation symbol.
      - D:         Complex RFF activity dimension (32 frequencies).
      - L, LS, ES, RL: RFF codebook hyperparameters (latent dim,
                   lengthscale, embedding scale, ridge lambda).

    Outputs:
      - ``pipeline_output_bon_v3.npz``: Compressed archive with all
        aligned signals, CSCG parameters, and RFF codes.
      - ``metadata_bon_v2.json``: Pipeline configuration and summary
        statistics for reproducibility.
    """
    SESSIONS = (3, 4, 5, 6, 7, 8, 9, 10)
    BIN_W = 0.250; N_LC = 200; K = 8; CSCG_IT = 60
    D = 32; L = 8; LS = 1.0; ES = 3.0; RL = 1e-3

    print("=" * 60)
    print("Experiment X Pipeline v5 — Bon + UTR (N_LC=200)")
    print("=" * 60)

    # ── Step 1: Load spike timestamps from Bon .mat files ───────────
    print("\n[1] Loading spikes...")
    st = load_spike_times(SESSIONS)
    Nn = len(st)

    # ── Step 2: Load behavioral position and task structure ─────────
    print("\n[2] Loading task + position...")
    data = load_task_and_position(SESSIONS)

    # Determine the overlapping time window between spike and behavioral data
    # so that all subsequent processing operates on the intersection.
    t0 = max(st[0][0] if len(st[0]) else 0, data[0, 0])
    t1 = min(max(s[-1] if len(s) else 0 for s in st), data[-1, 0])
    print(f"  Time: [{t0:.0f}, {t1:.0f}] = {(t1-t0)/3600:.1f} hours")

    # ── Step 3: Bin spikes into a count matrix at 250 ms resolution ─
    print("\n[3] Spike binning...")
    rt, tb = bin_spikes(st, t0, t1, BIN_W)

    # Trim behavioral data to the same time window as the spike bins
    mask = (data[:, 0] >= t0) & (data[:, 0] <= t1)
    data_t = data[mask]

    # ── Step 4: Discretize position into observations and derive actions ──
    print("\n[4] Observations + actions...")
    obs, _ = make_observations(data_t, N_LC)
    act, n_act = derive_actions_8dir(data_t)

    # ── Step 5: Train the CSCG (Action-Cloned HMM) ──────────────────
    # The CSCG learns observation-conditioned clone structure to resolve
    # positional aliasing.  Training uses per-epoch sequences split by
    # the epoch_id column in the behavioral data.
    print(f"\n[5] CSCG training...")
    model, bt = train_cscg(obs, act, data_t[:, 5], n_act, K, CSCG_IT)
    print(f"  b_t: {bt.shape}")

    # Extract CSCG parameters for saving (needed by downstream UTR analysis)
    n_obs = int(obs.max() + 1)
    T_mat = np.array(model.T, dtype=np.float32)   # (A, O, K, O, K) transition tensor
    pi_mat = np.array(model.pi, dtype=np.float32)  # (O, K) observation-conditioned priors
    print(f"  T shape: {T_mat.shape}, pi shape: {pi_mat.shape}")

    # ── Step 6: Run the UTR encode-decode-transition loop ───────────
    # Generate RFF codebook and ridge operators, then run the full UTR
    # pipeline to produce complex activity vectors h_t.
    print(f"\n[6] UTR (D={D})...")
    rng = np.random.default_rng(SEED + 1)
    phi, gr, ro = make_rff_codes(rng, obs.max() + 1, K, D, L, LS, ES, RL)
    ht = run_utr(model, obs, act, bt, phi, ro, D)
    print(f"  h_t: {ht.shape}")

    # ── Step 7: Align all signals to spike-bin timestamps ───────────
    # The CSCG posteriors and UTR activities are originally at the
    # behavioral sampling rate; we align them to the spike-bin centers
    # by nearest-timestamp matching.
    print("\n[7] Aligning...")
    ra, ba, ha = align(rt, tb, bt, ht, data_t)
    # Remove time bins with zero total spike count (dead time)
    active = ra.sum(1) > 0
    ra = ra[active]; ba = ba[active]; ha = ha[active]
    ta = tb[active]
    print(f"  Active bins: {len(ra)}/{len(active)}")

    # ── Step 8: Align discrete obs/action labels to spike bins ──────
    print("\n[8] Aligning obs/actions to spike bins...")
    obs_a, act_a = align_discrete(data_t, obs, act, ta)
    obs_a = obs_a.astype(np.int64)
    act_a = act_a.astype(np.int64)
    print(f"  obs_aligned: {obs_a.shape}, actions_aligned: {act_a.shape}")

    # ── Save all outputs to a compressed .npz archive ───────────────
    # The archive contains:
    #   - Aligned signals (r_t, b_t, h_t) at spike-bin resolution
    #   - RFF codebook (phi, ro) for on-the-fly UTR reconstruction
    #   - CSCG parameters (T, pi) for belief propagation
    #   - Aligned observation/action labels for sequence replay
    outfile = OUT_DIR / "pipeline_output_bon_v3.npz"
    np.savez_compressed(str(outfile),
        # Original signals
        r_t=ra.astype(np.float32),
        b_t=ba.astype(np.float32),
        h_t_real=ha.real.astype(np.float32),
        h_t_imag=ha.imag.astype(np.float32),
        t_bins=ta.astype(np.float32),
        n_neurons=Nn, D=D, K=K,
        # UTR codes (for on-the-fly bind/unbind/rebind computation)
        phi_real=phi.real.astype(np.float32),
        phi_imag=phi.imag.astype(np.float32),
        ro_real=ro.real.astype(np.float32),
        ro_imag=ro.imag.astype(np.float32),
        # CSCG parameters
        T_matrix=T_mat,
        pi_matrix=pi_mat,
        # Aligned observations and actions
        obs_t=obs_a,
        actions_t=act_a,
    )

    # Write a metadata JSON file for reproducibility and provenance tracking
    meta = {"data": "hc-6/Bon v4", "sessions": list(SESSIONS),
            "n_neurons": Nn, "n_bins": len(ra), "bin_width_s": BIN_W,
            "D": D, "K": K, "n_lc_bins": N_LC, "n_actions": n_act,
            "spike_total": int(ra.sum()), "active_pct": float(active.mean() * 100),
            "n_obs": n_obs}
    (OUT_DIR / "metadata_bon_v2.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nDone. Saved to {outfile}")


if __name__ == "__main__":
    main()
