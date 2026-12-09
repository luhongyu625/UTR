#!/usr/bin/env python3
"""
Place-field heatmap from RAW position data (~30Hz)
===================================================
Computes traditional place fields by binning spike times against
continuous position samples, then draws a CSCG-style diagonal heatmap.

Unlike the previous version (which used 250ms spike-bin-aligned obs_t),
this version preserves the full 30 Hz spatial resolution, producing
cleaner place fields with better spatial coverage and diagonal structure.
"""

import numpy as np
import scipy.io
from pathlib import Path
from collections import defaultdict
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.ndimage import gaussian_filter1d

# ─── Paths ────────────────────────────────────────────────────────
DATA_DIR  = Path("./neural_data/hc-6/data/Bon")
OUT_DIR   = Path("./experiment_x_outputs/results/placefield_figures")

N_LC_BINS = 60
LC_RANGE = (60, 230)
SMOOTH_SIGMA = 2.0
MIN_PEAK_DELTA = 0.05  # minimum peak prominence for place cell filtering

# ─── rcParams ─────────────────────────────────────────────────────
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
    "font.size": 7,
    "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 0.6,
    "svg.fonttype": "none", "pdf.fonttype": 42,
})
PAL = {"red_strong": "#B64342", "blue_main": "#0F4D92",
       "neutral_mid": "#767676", "neutral_dark": "#4D4D4D"}


# ═══════════════════════════════════════════════════════════════════
# 1. Load spike times (same as pipeline)
# ═══════════════════════════════════════════════════════════════════

def load_spike_times(session_ids=(3,4,5,6,7,8,9,10)):
    """Load spike time arrays from CRCNS hc-6 Bon dataset (.mat files).

    Iterates over sessions, epochs, tetrodes, and units to extract spike
    timestamps for each neuron. Neurons with fewer than 10 spikes are
    discarded. These raw spike times are later binned against position
    to compute classical place fields.

    Args:
        session_ids: Tuple of session numbers to load (1-indexed).

    Returns:
        List of 1-D float64 arrays, one per neuron, containing sorted
        spike timestamps (in seconds).
    """
    all_spikes = defaultdict(list)
    for sid in session_ids:
        f = DATA_DIR / f"bonspikes{sid:02d}.mat"
        if not f.exists(): continue
        d = scipy.io.loadmat(str(f), struct_as_record=False)
        # Navigate the nested struct: spikes[sid] -> epochs -> tetrodes -> units
        day_data = d['spikes'][0, sid-1]
        for e in range(day_data.shape[1]):
            ed = day_data[0, e]
            if ed.size == 0 or ed.shape[1] == 0: continue
            for t in range(ed.shape[1]):
                tet = ed[0, t]
                for u in range(tet.shape[1]):
                    unit = tet[0, u]
                    cell = unit[0, 0] if unit.shape[1] > 0 else None
                    if cell is None: continue
                    if not hasattr(cell, '_fieldnames'): continue
                    sd = getattr(cell, 'data', None)
                    if sd is not None and sd.size > 0:
                        times = sd[:, 0].astype(np.float64).ravel()
                        all_spikes[(e, t, u)].append(times)

    # Merge spikes from the same (epoch, tetrode, unit) key across sessions
    spike_times = []
    for key in sorted(all_spikes):
        combined = np.concatenate(all_spikes[key])
        combined.sort()
        # Filter out neurons with too few spikes for reliable place field estimation
        if len(combined) > 10:
            spike_times.append(combined)

    N = len(spike_times)
    total = sum(len(s) for s in spike_times)
    print(f"  {N} neurons, {total:,} total spikes")
    return spike_times


# ═══════════════════════════════════════════════════════════════════
# 2. Load position + linearcoord (at raw 30Hz — no spike binning)
# ═══════════════════════════════════════════════════════════════════

def load_position_raw(session_ids=(3,4,5,6,7,8,9,10)):
    """Return (time, x_pos, y_pos, track_id) at raw sampling rate.

    Loads position data from the CRCNS hc-6 Bon dataset at the original
    ~30 Hz sampling rate (no spike-bin alignment). Sleep epochs are
    excluded, and each epoch is tagged with a track ID (A=0, B=1) based
    on the task description. The full-resolution position samples are
    essential for producing clean place fields with good spatial coverage.

    Args:
        session_ids: Tuple of session numbers to load (1-indexed).

    Returns:
        Array of shape ``(M, 4)`` with columns [time, x, y, track_id],
        sorted by time.
    """
    records = []
    for sid in session_ids:
        pf = DATA_DIR / f"bonpos{sid:02d}.mat"
        tf = DATA_DIR / f"bontask{sid:02d}.mat"
        if not pf.exists() or not tf.exists(): continue

        pd = scipy.io.loadmat(str(pf))
        td = scipy.io.loadmat(str(tf))
        if pd['pos'].shape[1] < sid or td['task'].shape[1] < sid: continue

        pos_day = pd['pos'][0, sid-1]
        task_day = td['task'][0, sid-1]

        for e in range(min(pos_day.shape[1], task_day.shape[1])):
            pe = pos_day[0, e]
            te = task_day[0, e]
            if pe.size == 0 or te.size == 0 or te.shape[1] == 0: continue
            if not pe.dtype.names: continue
            # Extract the position data struct (time, x, y columns)
            pos_data = pe['data'][0, 0]

            inner = te[0, 0]
            if not hasattr(inner, 'dtype') or not inner.dtype.names: continue
            ttype = str(inner['type'][0]) if 'type' in inner.dtype.names else '?'
            # Skip sleep epochs — only running sessions have valid place fields
            if 'sleep' in ttype.lower(): continue

            # Determine track identity from the task description
            desc = str(inner['description'][0]) if 'description' in inner.dtype.names else '?'
            track_id = 0 if 'A' in desc else 1

            t_vec = pos_data[:, 0]
            x_vec = pos_data[:, 1]
            y_vec = pos_data[:, 2]
            N = len(t_vec)
            for i in range(N):
                records.append([t_vec[i], float(x_vec[i]), float(y_vec[i]), float(track_id)])

    if len(records) == 0:
        raise RuntimeError("No position data loaded")
    data = np.array(records, dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(-1, 4)
    data = data[np.argsort(data[:, 0])]
    print(f"  {len(data):,} raw position samples, "
          f"TrackA={(data[:,3]==0).sum():,}, TrackB={(data[:,3]==1).sum():,}")
    return data

    if len(records) == 0:
        raise RuntimeError("No position data loaded")
    data = np.array(records, dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(-1, 3)
    data = data[np.argsort(data[:, 0])]
    print(f"  {len(data):,} raw position samples, "
          f"TrackA={(data[:,2]==0).sum():,}, TrackB={(data[:,2]==1).sum():,}")
    return data


# ═══════════════════════════════════════════════════════════════════
# 3. Compute firing-rate maps (classical place fields)
# ═══════════════════════════════════════════════════════════════════

def compute_firing_rate_maps(spike_times, pos_data, n_bins=N_LC_BINS,
                              speed_min=2.0):
    """Classical place field computation using x-position (column 1).

    Computes per-neuron firing rate maps by:
      1. Binning position samples into spatial bins along the x-axis.
      2. Computing occupancy (dwell time) per bin, with a speed filter
         to exclude periods of low locomotion.
      3. Assigning each spike to a spatial bin via timestamp lookup.
      4. Dividing spike counts by occupancy to get firing rates (Hz).
      5. Gaussian-smoothing the rate maps along the spatial axis.
      6. Identifying place cells via peak-to-mean ratio threshold.
      7. Z-scoring each neuron's rate map for visualization.

    These raw neural place fields can be compared with UTR-generated
    place fields to assess whether UTR's learned representations
    capture the same spatial tuning structure.

    pos_data: (M, 4) — [time, x, y, track_id]
    Uses x-position (column 1) as 1D spatial axis, binned across the full
    x-range of the data (auto-detected or specified).

    Args:
        spike_times: List of spike timestamp arrays, one per neuron.
        pos_data: Position array of shape ``(M, 4)`` — [time, x, y, track_id].
        n_bins: Number of spatial bins along the x-axis.
        speed_min: Minimum speed (cm/s) for occupancy inclusion.

    Returns:
        Tuple ``(rate_z, sort_order, x_bins, n_place)`` where ``rate_z``
        is the z-scored rate map of shape ``(n_bins, N)``, ``sort_order``
        is the neuron index array (place cells sorted by peak position),
        ``x_bins`` are the bin edges, and ``n_place`` is the count of
        identified place cells.
    """
    x_vals = pos_data[:, 1]
    x_min, x_max = 20, 240  # full x-range from data inspection
    x_bins = np.linspace(x_min, x_max, n_bins + 1)
    x_idx = np.clip(np.digitize(x_vals, x_bins) - 1, 0, n_bins - 1)
    t_pos = pos_data[:, 0]

    # Speed filter (based on x-displacement): exclude low-speed periods
    # where the animal is resting, as these inflate occupancy without
    # reflecting active place-field firing
    dt = np.diff(t_pos, prepend=t_pos[0])
    speed = np.abs(np.diff(x_vals, prepend=x_vals[0])) / np.maximum(dt, 0.001)
    speed_mask = speed >= speed_min

    # Occupancy (in seconds) per spatial bin — only counts time spent
    # moving above the speed threshold
    occupancy = np.zeros(n_bins)
    for b in range(n_bins):
        m = (x_idx == b) & speed_mask
        if m.sum() > 1:
            t_bin = t_pos[m]
            occupancy[b] = np.sum(np.diff(t_bin, prepend=t_bin[0]))

    N = len(spike_times)
    rate_maps = np.zeros((n_bins, N))

    for ni, st in enumerate(spike_times):
        if len(st) == 0: continue
        # For each spike, find which spatial bin it occurred in by
        # looking up the nearest position sample at the spike timestamp
        spike_x = np.zeros(len(st))
        for si, ts in enumerate(st):
            j = np.searchsorted(t_pos, ts)
            j = min(j, len(t_pos) - 1)
            spike_x[si] = x_vals[j]

        # Assign spikes to spatial bins and count per bin
        spike_bin = np.clip(np.digitize(spike_x, x_bins) - 1, 0, n_bins - 1)
        spike_counts = np.bincount(spike_bin, minlength=n_bins).astype(float)

        # Firing rate = spike count / occupancy time (Hz)
        for b in range(n_bins):
            if occupancy[b] > 0.1:
                rate_maps[b, ni] = spike_counts[b] / occupancy[b]

    # Smooth rate maps along the spatial axis to reduce binning noise
    rate_maps = gaussian_filter1d(rate_maps, sigma=SMOOTH_SIGMA, axis=0)

    # Identify place cells: neurons with a clear spatial tuning peak
    # (peak firing rate > 1.5x the mean firing rate across bins)
    rate_peak = rate_maps.max(0)
    rate_mean = rate_maps.mean(0) + 1e-8
    peak_ratio = rate_peak / rate_mean
    is_place_cell = peak_ratio > 1.5  # peak > 1.5x mean

    place_bins = np.argmax(rate_maps, 0)
    place_ratio = peak_ratio

    print(f"  {is_place_cell.sum()}/{N} place cells (peak>1.5x mean)")

    # Sort: place cells by peak position (produces diagonal structure
    # in the heatmap), then non-place cells
    place_idx = np.where(is_place_cell)[0]
    nonplace_idx = np.where(~is_place_cell)[0]

    # Sort place cells by their peak bin location for diagonal display
    place_sorted = place_idx[np.argsort(place_bins[place_idx])]

    # Use only place cells for the sort order (clean diagonal display)
    sort_order = place_sorted

    # Z-score each neuron's rate map for consistent color scaling
    rate_z = np.zeros_like(rate_maps)
    for ni in range(N):
        std = rate_maps[:, ni].std() + 1e-8
        rate_z[:, ni] = (rate_maps[:, ni] - rate_maps[:, ni].mean()) / std

    return rate_z, sort_order, x_bins, is_place_cell.sum()


# ═══════════════════════════════════════════════════════════════════
# 4. Plot
# ═══════════════════════════════════════════════════════════════════

def plot_place_fields_raw(rate_maps, sort_order, x_bins, n_neurons, n_place):
    """Plot a CSCG-style diagonal place-field heatmap.

    Renders the z-scored firing rate maps as a heatmap with neurons sorted
    by peak position (producing a diagonal band when place fields are
    well-organized). A dashed line separates place cells from non-place
    cells. The figure is styled for publication-quality output.

    Args:
        rate_maps: Z-scored rate maps of shape ``(n_bins, N)``.
        sort_order: Neuron index array (place cells sorted by peak position).
        x_bins: Spatial bin edges.
        n_neurons: Total number of neurons.
        n_place: Number of identified place cells.

    Returns:
        The matplotlib Figure object.
    """
    x_centers = (x_bins[:-1] + x_bins[1:]) / 2

    fig = plt.figure(figsize=(5.5, 7.5))
    gs = GridSpec(1, 1, figure=fig,
                  left=0.13, right=0.94, top=0.96, bottom=0.08)

    ax = fig.add_subplot(gs[0, 0])
    n_display = len(sort_order)

    im = ax.pcolormesh(x_centers, np.arange(n_display),
                       rate_maps[:, sort_order].T,
                       cmap="YlOrRd", shading="auto",
                       vmin=-1.5, vmax=4.5, rasterized=True)

    if n_place < n_display:
        ax.axhline(y=n_place, color=PAL["blue_main"], lw=1.0, ls="--", alpha=0.5)
        ax.text(x_centers[-1] + 2, n_place, f"{n_place} place cells",
                fontsize=5.5, color=PAL["blue_main"], va="center", ha="left")

    ax.set_xlabel("X position (cm)", fontsize=7, color=PAL["neutral_dark"])
    ax.set_ylabel(f"Neuron # ({n_display} total)", fontsize=7,
                  color=PAL["neutral_dark"])
    ax.set_title(f"Place fields — {n_place}/{n_neurons} place cells",
                 fontsize=9, fontweight="bold", color=PAL["neutral_dark"], pad=4)
    ax.set_ylim(0, n_display)
    ax.set_xlim(x_bins[0], x_bins[-1])

    cbar = plt.colorbar(im, ax=ax, pad=0.01, aspect=40)
    cbar.set_label("Z-scored firing rate", fontsize=6, color=PAL["neutral_mid"])
    cbar.ax.tick_params(labelsize=5)

    # Footer
    fig.text(0.5, 0.01,
             f"CRCNS hc-6/Bon  |  {n_neurons} CA1+CA3 neurons  |  "
             f"8 sessions  |  speed > 2 cm/s  |  smoooth ={SMOOTH_SIGMA} bins",
             ha="center", fontsize=5.5, color=PAL["neutral_mid"], style="italic")

    return fig


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    """Run the raw place-field analysis pipeline end-to-end.

    Loads spike times and raw position data from the CRCNS hc-6 Bon
    dataset, computes classical firing-rate maps, and generates a
    diagonal place-field heatmap saved in SVG, PDF, and PNG formats.
    """
    print("=" * 50)
    print("Place-field heatmap (RAW position data)")
    print("=" * 50)

    print("\n[1] Loading spike times...")
    spike_times = load_spike_times()

    print("\n[2] Loading raw position data...")
    pos_data = load_position_raw()

    print("\n[3] Computing firing-rate maps...")
    rate_z, sort_order, lc_bins, n_place = compute_firing_rate_maps(
        spike_times, pos_data)

    print(f"\n[4] Plotting {len(sort_order)} neurons...")
    fig = plot_place_fields_raw(rate_z, sort_order, lc_bins,
                                 len(spike_times), n_place)

    # Save
    for fmt, kw in [("svg", {}), ("pdf", {}), ("png", {"dpi": 600})]:
        pth = OUT_DIR / f"experiment_x_placefield_raw.{fmt}"
        try:
            fig.savefig(str(pth), bbox_inches="tight", facecolor="white",
                        edgecolor="none", **kw)
            print(f"  Saved: {pth}")
        except PermissionError:
            fallback = Path(".") / f"experiment_x_placefield_raw.{fmt}"
            fig.savefig(str(fallback), bbox_inches="tight", facecolor="white",
                        edgecolor="none", **kw)
            print(f"  Saved (fallback): {fallback}")

    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    main()
