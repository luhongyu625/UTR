#!/usr/bin/env python3
"""Place-field comparison between biological hippocampal neurons and UTR model.

This script generates the Figure-8 place field figure (v5) that compares
real CA1/CA3 spike data with the UTR (Unbind-Transfer-Rebind) model output.

Pipeline overview
-----------------
1.  Load spike times from CRCNS hc-6/Bon recordings (sessions 3-10).
2.  Load 2-D position tracks and filter for running epochs (speed >= 2 px/s).
3.  Project every position onto the figure-8 arc and bin into ``N_BINS``
    arc-length segments to obtain per-bin occupancy and firing-rate maps.
4.  Compute neural place fields: z-scored rate maps, place-cell selection
    (peak/mean ratio threshold), and neuron sorting by peak location.
5.  Load the pre-computed UTR hidden states (``|h_t|^2`` power) and bin
    them into the same arc-length segments, yielding a directly comparable
    UTR "rate map".
6.  Plot a two-panel comparison (neural vs. UTR) with shared arc-length
    axis and independent percentile-based colour scales.

The figure demonstrates that UTR hidden dimensions exhibit place-field-like
spatial tuning qualitatively similar to biological hippocampal place cells.
"""

import numpy as np, scipy.io
from pathlib import Path
from collections import defaultdict
from scipy.ndimage import gaussian_filter1d
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# -- Paths -----------------------------------------------------------------
DATA_DIR  = Path("./neural_data/hc-6/data/Bon")
PIPELINE_NPZ = Path("./experiment_x_outputs/results/pipeline_output_bon_v3.npz")
OUT_DIR = Path("./experiment_x_outputs/results/placefield_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -- Analysis parameters ---------------------------------------------------
# N_BINS      : number of arc-length bins along the figure-8 path.
# SMOOTH_SIGMA: Gaussian smoothing sigma (in bins) applied along the arc axis.
# PLACE_THRESH: peak-rate / mean-rate ratio above which a cell is a place cell.
# MAX_MEAN_FR : cells with higher mean firing rate are discarded as noisy.
N_BINS = 60; SMOOTH_SIGMA = 1.5; PLACE_THRESH = 1.5; MAX_MEAN_FR = 20.0

# -- Colour palette ---------------------------------------------------------
PAL = {"red_strong": "#B64342", "blue_main": "#0F4D92",
       "neutral_mid": "#767676", "neutral_dark": "#4D4D4D"}

# -- Matplotlib style (publication-grade, editable text) --------------------
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7, "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 0.6, "svg.fonttype": "none", "pdf.fonttype": 42,
})

# Ordered (x, y) pixel coordinates tracing the Bon figure-8 track.
# The path is a closed loop — the first and last waypoints are identical.
FIG8_WAYPOINTS = np.array([
    [212, 77], [196, 78], [182, 80], [183, 115], [184, 152],
    [201, 151], [218, 150], [200, 155], [170, 158], [143, 160],
    [108, 161], [72, 162], [71, 145], [69, 128], [105, 126],
    [141, 124], [170, 100], [195, 88], [212, 77],
])


def project_to_figure8(x, y, waypoints):
    """Project 2-D positions onto the figure-8 arc and return normalised arc lengths.

    For every input point this function finds the closest point on the
    piece-wise linear path defined by ``waypoints`` and converts that
    location into a scalar in [0, 1] representing fractional progress along
    the total arc length of the track.

    Args:
        x: 1-D array of x-coordinates (pixels).
        y: 1-D array of y-coordinates (pixels).
        waypoints: (M, 2) array of ordered track vertices defining the path.

    Returns:
        arc: 1-D array of normalised arc lengths in [0, 1], one per input point.
    """
    n_seg = len(waypoints) - 1
    seg_vecs = waypoints[1:] - waypoints[:-1]
    seg_lens = np.sqrt(np.sum(seg_vecs**2, axis=1))
    # Cumulative length at the start of each segment (for arc-length lookup).
    cum_lens = np.concatenate([[0], np.cumsum(seg_lens)[:-1]])
    total_len = np.sum(seg_lens)
    N = len(x); arc = np.zeros(N)
    for i in range(N):
        p = np.array([x[i], y[i]])
        best_dist, best_t, best_seg = np.inf, 0.0, 0
        # Brute-force nearest-segment search across all path segments.
        for k in range(n_seg):
            a, b = waypoints[k], waypoints[k+1]
            ab = b - a; ap = p - a
            # Parametric position of the projection of p onto segment k.
            t = np.dot(ap, ab) / max(np.dot(ab, ab), 1e-12)
            t = np.clip(t, 0.0, 1.0)
            dist = np.sum((p - (a + t*ab))**2)
            if dist < best_dist: best_dist, best_t, best_seg = dist, t, k
        # Convert the local segment parameter into a global normalised arc length.
        arc[i] = (cum_lens[best_seg] + best_t * seg_lens[best_seg]) / total_len
    return arc


# ═══ Data loading ═══

def load_spike_times():
    """Load spike timestamps for all neurons across CRCNS hc-6/Bon sessions.

    Iterates over recording sessions 3-10, unpacking the nested MATLAB
    ``spikes`` struct (epoch → tetrode → unit → cell → data).  Spike times
    belonging to the same (epoch, tetrode, unit) key are concatenated and
    sorted.  Neurons with fewer than 10 spikes are discarded.

    Returns:
        list of 1-D ``np.ndarray``: each entry holds sorted spike times
        (in seconds) for one retained neuron.
    """
    spikes_dict = defaultdict(list)
    for sid in range(3, 11):
        f = DATA_DIR / f"bonspikes{sid:02d}.mat"
        if not f.exists(): continue
        d = scipy.io.loadmat(str(f), struct_as_record=False)
        day_data = d["spikes"][0, sid-1]
        # Drill down: epoch → tetrode → unit → cell struct.
        for e in range(day_data.shape[1]):
            ed = day_data[0, e]
            if ed.size == 0 or ed.shape[1] == 0: continue
            for t in range(ed.shape[1]):
                tet = ed[0, t]
                for u in range(tet.shape[1]):
                    unit = tet[0, u]; cell = unit[0, 0] if unit.shape[1] > 0 else None
                    if cell is None or not hasattr(cell, "_fieldnames"): continue
                    sd = getattr(cell, "data", None)
                    if sd is not None and sd.size > 0:
                        spikes_dict[(e, t, u)].append(sd[:, 0].astype(np.float64).ravel())
    # Concatenate per-neuron spike trains and keep only those with enough spikes.
    spike_times = []
    for key in sorted(spikes_dict):
        combined = np.concatenate(spikes_dict[key]); combined.sort()
        if len(combined) > 10: spike_times.append(combined)
    print(f"  {len(spike_times)} neurons")
    return spike_times


def load_position_2d():
    """Load 2-D position tracks and keep only running epochs.

    For each session the ``pos`` and ``task`` MATLAB structs are loaded.
    Sleep epochs are skipped.  Running speed is computed from successive
    position samples; only samples where speed >= 2 px/s are retained
    (the animal is actively locomoting, which is when place fields fire).

    Returns:
        data: (M, 3) array of [time, x, y] samples sorted by time.
    """
    records = []
    for sid in range(3, 11):
        pf = DATA_DIR / f"bonpos{sid:02d}.mat"; tf = DATA_DIR / f"bontask{sid:02d}.mat"
        if not pf.exists() or not tf.exists(): continue
        pd = scipy.io.loadmat(str(pf)); td = scipy.io.loadmat(str(tf))
        pos_day = pd["pos"][0, sid-1]; task_day = td["task"][0, sid-1]
        for e in range(min(pos_day.shape[1], task_day.shape[1])):
            pe = pos_day[0, e]; te = task_day[0, e]
            if pe.size == 0 or te.size == 0 or te.shape[1] == 0: continue
            if not pe.dtype.names: continue
            pos_data = pe["data"][0, 0]
            inner = te[0, 0]
            if not hasattr(inner, "dtype") or not inner.dtype.names: continue
            ttype = str(inner["type"][0]) if "type" in inner.dtype.names else "?"
            # Skip sleep / rest epochs — place fields are only active during running.
            if "sleep" in ttype.lower(): continue
            t_vec = pos_data[:, 0]; x_vec = pos_data[:, 1]; y_vec = pos_data[:, 2]
            # Instantaneous speed via finite differences (px/s).
            dt = np.diff(t_vec, prepend=t_vec[0])
            speed = np.sqrt(np.diff(x_vec, prepend=x_vec[0])**2 +
                            np.diff(y_vec, prepend=y_vec[0])**2)/np.maximum(dt, 0.001)
            # Keep only running epochs where the animal moves fast enough.
            mask = speed >= 2.0
            for i in np.where(mask)[0]:
                records.append([t_vec[i], float(x_vec[i]), float(y_vec[i])])
    data = np.array(records, dtype=np.float64)
    data = data[np.argsort(data[:, 0])]  # ensure global time ordering
    print(f"  {len(data):,} position samples")
    return data


# ═══ Neural ═══

def compute_neural_placefields(spike_times, pos_data):
    """Compute z-scored firing-rate maps and place-cell classification for neurons.

    Place fields are derived from biological spike data as follows:
      1.  Project positions onto the figure-8 arc (``project_to_figure8``).
      2.  Bin the arc into ``N_BINS`` segments and compute per-bin
          occupancy (total dwell time).
      3.  Assign each spike to the bin of the animal's current arc position.
      4.  Firing rate = spike count / occupancy for each (bin, neuron) pair.
      5.  Smooth along the arc axis, z-score each neuron, then classify
          place cells via a peak/mean-rate ratio threshold.

    Args:
        spike_times: list of 1-D spike-time arrays, one per neuron.
        pos_data: (M, 3) array of [time, x, y] running-position samples.

    Returns:
        Tuple ``(rz, so, arc_bins, n_place, n_neurons, vmin, vmax)`` where:
            - rz       : (N_BINS, n_neurons) z-scored, smoothed rate maps.
            - so       : neuron sort order (place cells first, by peak location).
            - arc_bins : bin edges on [0, 1].
            - n_place  : number of classified place cells.
            - n_neurons: total neurons after filtering.
            - vmin/vmax : 3rd-97th percentile colour range.
    """
    # Step 1-2: project positions to arc and assign to bins.
    arc = project_to_figure8(pos_data[:, 1], pos_data[:, 2], FIG8_WAYPOINTS)
    t_pos = pos_data[:, 0]
    arc_bins = np.linspace(0, 1, N_BINS + 1)
    arc_idx = np.clip(np.digitize(arc, arc_bins)-1, 0, N_BINS-1)
    # Per-bin dwell time (occupancy) from time differences within each bin.
    occupancy = np.zeros(N_BINS)
    for b in range(N_BINS):
        m = arc_idx == b
        if m.sum() > 1: occupancy[b] = np.sum(np.diff(t_pos[m], prepend=t_pos[m][0]))
    N = len(spike_times); rate_maps = np.zeros((N_BINS, N)); mean_fr = np.zeros(N)
    # Step 3-4: assign spikes to arc bins and compute firing rates.
    for ni, st in enumerate(spike_times):
        if len(st) == 0: continue
        spike_arc = np.zeros(len(st))
        for si, ts in enumerate(st):
            j = min(np.searchsorted(t_pos, ts), len(t_pos)-1)
            spike_arc[si] = arc[j]
        sb = np.clip(np.digitize(spike_arc, arc_bins)-1, 0, N_BINS-1)
        sc = np.bincount(sb, minlength=N_BINS).astype(float)
        mean_fr[ni] = len(st)/max(occupancy.sum(), 1.0)
        for b in range(N_BINS):
            if occupancy[b] > 0.1: rate_maps[b, ni] = sc[b]/occupancy[b]
    # Step 5a: discard high-rate interneurons, then smooth along arc.
    valid = mean_fr < MAX_MEAN_FR; n_filt = N - valid.sum()
    rate_maps = rate_maps[:, valid]
    rate_maps = gaussian_filter1d(rate_maps, sigma=SMOOTH_SIGMA, axis=0)
    # Step 5b: place-cell criterion — peak rate must exceed PLACE_THRESH × mean.
    rm = rate_maps.mean(0)+1e-8; pr = rate_maps.max(0)/rm
    is_place = pr > PLACE_THRESH; pb = np.argmax(rate_maps, 0)
    # Sort neurons: place cells first (by peak bin), then non-place cells.
    pi = np.where(is_place)[0]; npi = np.where(~is_place)[0]
    so = np.concatenate([pi[np.argsort(pb[pi])], npi[np.argsort(pb[npi])]])
    # Z-score each neuron's rate map for cross-neuron comparison.
    rz = np.zeros_like(rate_maps)
    for ni in range(rate_maps.shape[1]):
        s = rate_maps[:, ni].std()+1e-8
        rz[:, ni] = (rate_maps[:, ni]-rate_maps[:, ni].mean())/s
    print(f"  Neural: {rate_maps.shape[1]} neurons, {len(pi)} place cells")
    # Percentile-based color range (robust to outliers)
    n_flat = rz[:, so].ravel()
    n_vmin = np.percentile(n_flat, 3); n_vmax = np.percentile(n_flat, 97)
    print(f"  Neural color: [{n_vmin:.2f}, {n_vmax:.2f}]")
    return rz, so, arc_bins, len(pi), rate_maps.shape[1], n_vmin, n_vmax


# ═══ UTR continuous arc-length place fields ═══

def compute_utr_continuous(h_real, h_imag, t_bins, pos_data, n_bins=N_BINS):
    """Bin UTR |h|^2 power directly into arc-length bins (same as neural).

    The UTR model produces a complex hidden state h_t at each time bin.
    Its squared magnitude |h_t|^2 (summed over the real and imaginary parts)
    is analogous to a firing rate: it represents how strongly each UTR
    dimension is "active" at that spatial location.  By binning this power
    into the same arc-length segments used for neural data, we obtain a
    UTR "rate map" that can be directly compared with biological place fields.

    Args:
        h_real: (T_bins, D) real part of the UTR hidden state.
        h_imag: (T_bins, D) imaginary part of the UTR hidden state.
        t_bins: (T_bins,) time stamps for the UTR bins.
        pos_data: (M, 3) array of [time, x, y] running-position samples.
        n_bins: number of arc-length bins.

    Returns:
        Tuple ``(utr_z, utr_sort, arc_bins, D, vmin, vmax)`` where:
            - utr_z    : (n_bins, D) z-scored, smoothed UTR power map.
            - utr_sort : dimension sort order (by peak bin).
            - arc_bins : bin edges on [0, 1].
            - D        : number of UTR dimensions.
            - vmin/vmax: 3rd-97th percentile colour range.
    """
    # UTR "firing rate" analogue: squared magnitude of the complex hidden state.
    h_mag2 = h_real**2 + h_imag**2; D = h_mag2.shape[1]
    t_pos = pos_data[:, 0]
    # Project position samples to the figure-8 arc, then map UTR time bins
    # to their corresponding arc position.
    arc_all = project_to_figure8(pos_data[:, 1], pos_data[:, 2], FIG8_WAYPOINTS)
    t_arc = np.zeros(len(t_bins))
    for i, tb in enumerate(t_bins):
        j = min(np.searchsorted(t_pos, tb), len(t_pos)-1)
        t_arc[i] = arc_all[j]

    arc_bins = np.linspace(0, 1, n_bins + 1)
    arc_idx = np.clip(np.digitize(t_arc, arc_bins)-1, 0, n_bins-1)
    # Average |h|^2 power over all time bins falling in each arc segment.
    utr_rate = np.zeros((n_bins, D))
    for b in range(n_bins):
        m = arc_idx == b
        if m.sum() > 0: utr_rate[b] = h_mag2[m].mean(0)

    # Smooth along the arc axis (same kernel as the neural map).
    from scipy.ndimage import gaussian_filter1d
    utr_rate = gaussian_filter1d(utr_rate, sigma=SMOOTH_SIGMA, axis=0)

    # Z-score each UTR dimension for cross-dimension comparison.
    utr_z = np.zeros_like(utr_rate)
    for d in range(D):
        std = utr_rate[:, d].std()+1e-8
        utr_z[:, d] = (utr_rate[:, d] - utr_rate[:, d].mean())/std

    # Sort dimensions by their peak arc bin (matching the neural sort strategy).
    utr_peaks = np.argmax(utr_z, 0); utr_sort = np.argsort(utr_peaks)
    flat = utr_z[:, utr_sort].ravel()
    vmin = np.percentile(flat, 3); vmax = np.percentile(flat, 97)
    print(f"  UTR continuous: {D} dims x {n_bins} bins, "
          f"{sum([(arc_idx==b).sum()>0 for b in range(n_bins)])} occupied, "
          f"color [{vmin:.2f},{vmax:.2f}]")
    return utr_z, utr_sort, arc_bins, D, vmin, vmax


# ═══ Plot ═══

def plot_comparison(neural_z, neural_sort, arc_bins, n_place, n_neural,
                     utr_z, utr_sort, n_utr, utr_vmin, utr_vmax,
                     n_vmin, n_vmax):
    """Create the two-panel place-field comparison figure.

    Left panel  — biological neurons (z-scored firing rate).
    Right panel — UTR dimensions (z-scored |h_t|^2 power).

    Both panels share the arc-length x-axis but use independent percentile-
    based colour scales, since the neural and UTR distributions have
    different dynamic ranges.

    Args:
        neural_z      : (N_BINS, n_neural) z-scored neural rate maps.
        neural_sort   : neuron sort order.
        arc_bins      : bin edges on [0, 1].
        n_place       : number of place cells (horizontal divider line).
        n_neural      : total neurons.
        utr_z         : (N_BINS, n_utr) z-scored UTR power map.
        utr_sort      : dimension sort order.
        n_utr         : number of UTR dimensions.
        utr_vmin/vmax : UTR colour range.
        n_vmin/vmax   : neural colour range.

    Returns:
        matplotlib Figure object.
    """
    arc_centers = (arc_bins[:-1] + arc_bins[1:])/2

    fig = plt.figure(figsize=(9, 8))
    gs = GridSpec(1, 2, figure=fig, left=0.09, right=0.93, top=0.93, bottom=0.10,
                  wspace=0.22)

    # ── Left: Neural (percentile color range) ──
    ax_n = fig.add_subplot(gs[0, 0])
    im_n = ax_n.pcolormesh(arc_centers, np.arange(n_neural),
                            neural_z[:, neural_sort].T,
                            cmap="YlOrRd", shading="auto",
                            vmin=n_vmin, vmax=n_vmax, rasterized=True)
    if n_place < n_neural:
        ax_n.axhline(y=n_place, color=PAL["blue_main"], lw=1.0, ls="--", alpha=0.5)
    for bx in [0.38, 0.48, 0.78]:
        ax_n.axvline(x=bx, color="gray", lw=0.5, ls=":", alpha=0.4)
    ax_n.set_xlabel("Arc-length along figure-8 path", fontsize=9)
    ax_n.set_ylabel(f"Neuron # ({n_neural} total)", fontsize=9)
    ax_n.set_title(f"Neural — spike data", fontsize=10, fontweight="bold",
                   color=PAL["red_strong"], pad=6)
    ax_n.set_ylim(0, n_neural); ax_n.set_xlim(0, 1)
    plt.colorbar(im_n, ax=ax_n, pad=0.01, aspect=40).set_label("Z-scored firing rate", fontsize=6.5)

    # ── Right: UTR (continuous, independent color) ──
    ax_u = fig.add_subplot(gs[0, 1])
    im_u = ax_u.pcolormesh(arc_centers, np.arange(n_utr),
                            utr_z[:, utr_sort].T,
                            cmap="YlOrRd", shading="auto",
                            vmin=utr_vmin, vmax=utr_vmax, rasterized=True)
    for bx in [0.38, 0.48, 0.78]:
        ax_u.axvline(x=bx, color="gray", lw=0.5, ls=":", alpha=0.4)

    ax_u.set_xlabel("Arc-length along figure-8 path", fontsize=9)
    ax_u.set_ylabel(f"UTR dim # ({n_utr} total)", fontsize=9)
    ax_u.set_title(f"UTR — |h_t|^2 power", fontsize=10, fontweight="bold",
                   color=PAL["blue_main"], pad=6)
    ax_u.set_ylim(0, n_utr); ax_u.set_xlim(0, 1)
    plt.colorbar(im_u, ax=ax_u, pad=0.01, aspect=40).set_label("Z-scored |h|^2 power", fontsize=6.5)

    # Labels
    fig.text(0.31, 0.96, "CA1+CA3 spike data", ha="center", fontsize=7,
             color=PAL["red_strong"], style="italic")
    fig.text(0.77, 0.96, "UTR model", ha="center", fontsize=7,
             color=PAL["blue_main"], style="italic")
    fig.text(0.5, 0.01,
             "CRCNS hc-6/Bon  |  Figure-8 arc-length  |  "
             "both panels: 3%-97% percentile color scales",
             ha="center", fontsize=5.5, color=PAL["neutral_mid"], style="italic")

    return fig


# ═══ Main ═══

def main():
    """Run the full place-field comparison pipeline and save the figure.

    Executes the five-step pipeline described in the module docstring:
    load spikes, load positions, compute neural place fields, compute
    UTR continuous arc-length place fields, and plot the side-by-side
    comparison.  Output is saved as SVG, PDF, and PNG.
    """
    print("="*60)
    print("Figure-8 v5: Continuous UTR arc-length binning")
    print("="*60)
    # Step 1: load biological spike data.
    print("\n[1] Spike times..."); st = load_spike_times()
    # Step 2: load position tracks (running epochs only).
    print("\n[2] Position..."); pos = load_position_2d()
    # Step 3: compute neural place fields from spike + position data.
    print("\n[3] Neural...")
    nz, ns, ab, np_, nn, nvmin, nvmax = compute_neural_placefields(st, pos)
    # Step 4: load pre-computed UTR hidden states and bin them into arc lengths.
    print("\n[4] UTR (continuous arc-length)...")
    ud = np.load(str(PIPELINE_NPZ), allow_pickle=True)
    uz, us, _, nu, uvmin, uvmax = compute_utr_continuous(
        ud["h_t_real"], ud["h_t_imag"], ud["t_bins"], pos)
    # Step 5: render the comparison figure.
    print("\n[5] Plotting...")
    fig = plot_comparison(nz, ns, ab, np_, nn, uz, us, nu, uvmin, uvmax, nvmin, nvmax)

    # Save in multiple formats; skip if a file is locked (PermissionError).
    for f,k in [("svg",{}),("pdf",{}),("png",{"dpi":600})]:
        p = OUT_DIR/f"experiment_x_placefield_figure8_v5.{f}"
        try: fig.savefig(str(p), bbox_inches="tight", facecolor="white", edgecolor="none", **k)
        except PermissionError: pass
    # Also save a lower-resolution preview copy.
    pv = Path("D:/Workbudy_data/2026-06-01-15-50-29/experiment_x_placefield_figure8_v5.png")
    fig.savefig(str(pv), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n{pv.name}\nDone.")

if __name__ == "__main__": main()
