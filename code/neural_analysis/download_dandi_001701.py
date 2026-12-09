"""
DANDI 001701 dataset download script v3

Features:
- Multi-threaded concurrent download (default 4 workers, configurable)
- Real-time progress bar + overall progress
- Automatic retry (5 attempts, exponential backoff)
- Resumable download (completed files are skipped)
- Filter downloads by subject
- Automatic file size verification after download

Dataset: Aery Jones et al (2026)
"Entorhinal cortex represents task-relevant remote locations independent of CA1"
218 NWB files, ~5.80 GB, 12 mice
MEC + hippocampal Neuropixels simultaneous recording

Usage:
  python download_dandi_001701.py                    # Download all
  python download_dandi_001701.py --subjects AppleBottom Curie  # Download only specified subjects
  python download_dandi_001701.py --workers 8        # 8 worker threads
  python download_dandi_001701.py --dry-run          # List files only, do not download
"""
import argparse
import concurrent.futures
import json
import os
import sys
import threading
import time
from pathlib import Path

import requests

# ============================================================
# Config constants
# ============================================================
DANDI_ID = "001701"
VERSION = "0.260120.0303"
API_BASE = "https://api.dandiarchive.org/api"
DOWNLOAD_DIR = Path(r".\neural_data\DANDI-001701")
MANIFEST_PATH = DOWNLOAD_DIR / "manifest.json"
DEFAULT_WORKERS = 4
MAX_RETRIES = 5
CHUNK_SIZE = 256 * 1024  # 256 KB

# Disable system proxy (avoid local proxy interference)
for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(k, None)

# Thread-safe session
_session_local = threading.local()
_progress_lock = threading.Lock()
_stats_lock = threading.Lock()


def get_session():
    """One independent requests.Session per thread"""
    if not hasattr(_session_local, "session"):
        s = requests.Session()
        s.trust_env = False
        _session_local.session = s
    return _session_local.session


# ============================================================
# 1. Fetch asset list
# ============================================================
def fetch_assets():
    """Fetch all file metadata via DANDI API pagination"""
    url = f"{API_BASE}/dandisets/{DANDI_ID}/versions/{VERSION}/assets/"
    all_assets = []
    page = 1
    while True:
        print(f"  Fetching asset list (page {page})...", flush=True)
        resp = requests.get(url, params={"page_size": 100, "page": page}, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        all_assets.extend(data["results"])
        if data.get("next"):
            page += 1
        else:
            break
    return all_assets


# ============================================================
# 2. Single file download (with retry)
# ============================================================
def download_one(asset, stats):
    """Download a single file with retry and resume support"""
    asset_id = asset["asset_id"]
    rel_path = asset["path"]
    expected_size = asset["size"]
    full_path = DOWNLOAD_DIR / rel_path

    # Resume: skip if already fully downloaded
    if full_path.exists() and full_path.stat().st_size == expected_size:
        with _stats_lock:
            stats["skipped"] += 1
            stats["done_bytes"] += expected_size
        return ("skip", rel_path, expected_size)

    full_path.parent.mkdir(parents=True, exist_ok=True)
    download_url = f"{API_BASE}/assets/{asset_id}/download/"
    basename = full_path.name

    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            session = get_session()
            with session.get(download_url, stream=True, timeout=60, allow_redirects=True) as r:
                r.raise_for_status()
                total = int(r.headers.get("Content-Length", expected_size))
                written = 0
                with open(full_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=CHUNK_SIZE):
                        if chunk:
                            f.write(chunk)
                            written += len(chunk)
                            with _stats_lock:
                                stats["done_bytes"] += len(chunk)

            if full_path.stat().st_size == expected_size:
                with _stats_lock:
                    stats["downloaded"] += 1
                return ("ok", rel_path, expected_size)
            else:
                last_err = f"size mismatch {full_path.stat().st_size()} != {expected_size}"
        except Exception as e:
            last_err = str(e)
            # Clean up incomplete file
            if full_path.exists() and full_path.stat().st_size < expected_size:
                try:
                    full_path.unlink()
                except OSError:
                    pass
            # Exponential backoff
            wait = min(2 ** attempt, 30)
            print(f"    [Retry {attempt}/{MAX_RETRIES}] {basename} failed: {last_err}, retrying in {wait}s", flush=True)
            # Reset written byte count
            with _stats_lock:
                stats["done_bytes"] -= written if 'written' in dir() else 0
            time.sleep(wait)

    with _stats_lock:
        stats["failed"] += 1
    return ("fail", rel_path, expected_size)


# ============================================================
# 3. Progress display thread
# ============================================================
def progress_monitor(stats, total_bytes, total_files, stop_event):
    """Background thread, refreshes overall progress once per second"""
    start_time = time.time()
    while not stop_event.is_set():
        with _stats_lock:
            done = stats["done_bytes"]
            dl = stats["downloaded"]
            sk = stats["skipped"]
            fl = stats["failed"]

        elapsed = time.time() - start_time
        # Count only actually downloaded bytes (excluding skipped)
        real_downloaded = done - sk * 0  # done_bytes already includes skipped
        # Compute speed (based on downloaded file count timing)
        speed_mb = (done / (1024 * 1024)) / max(elapsed, 1)
        pct = done * 100 / total_bytes if total_bytes > 0 else 0
        remaining_mb = (total_bytes - done) / (1024 * 1024)
        eta_min = remaining_mb / max(speed_mb, 0.01) / 60 if speed_mb > 0.01 else 0

        bar_len = 30
        filled = int(bar_len * pct / 100)
        bar = "=" * filled + "-" * (bar_len - filled)

        sys.stdout.write(
            f"\r  [{bar}] {pct:5.1f}%  "
            f"{done/(1024**3):.2f}/{total_bytes/(1024**3):.2f} GB  "
            f"{speed_mb:.1f} MB/s  ETA {eta_min:.0f}min  "
            f"OK:{dl} Skip:{sk} Fail:{fl}"
        )
        sys.stdout.flush()
        stop_event.wait(1.0)

    # Final refresh
    with _stats_lock:
        done = stats["done_bytes"]
        dl = stats["downloaded"]
        sk = stats["skipped"]
        fl = stats["failed"]
    elapsed = time.time() - start_time
    speed_mb = (done / (1024 * 1024)) / max(elapsed, 1)
    pct = done * 100 / total_bytes if total_bytes > 0 else 0
    bar_len = 30
    filled = int(bar_len * pct / 100)
    bar = "=" * filled + "-" * (bar_len - filled)
    sys.stdout.write(
        f"\r  [{bar}] {pct:5.1f}%  "
        f"{done/(1024**3):.2f}/{total_bytes/(1024**3):.2f} GB  "
        f"{speed_mb:.1f} MB/s  "
        f"OK:{dl} Skip:{sk} Fail:{fl}\n"
    )
    sys.stdout.flush()


# ============================================================
# 4. Main program
# ============================================================
def main():
    parser = argparse.ArgumentParser(description=f"Download DANDI {DANDI_ID} dataset")
    parser.add_argument("--subjects", nargs="*", default=None,
                        help="Download only specified subjects (e.g. AppleBottom Curie)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help=f"Number of concurrent download workers (default {DEFAULT_WORKERS})")
    parser.add_argument("--dry-run", action="store_true",
                        help="List files only, do not download")
    args = parser.parse_args()

    print("=" * 60, flush=True)
    print(f"DANDI {DANDI_ID} dataset download", flush=True)
    print(f"Title: Entorhinal cortex represents task-relevant remote locations", flush=True)
    print(f"Version: {VERSION}", flush=True)
    print(f"Target: {DOWNLOAD_DIR}", flush=True)
    print(f"Workers: {args.workers}", flush=True)
    print("=" * 60, flush=True)

    # Fetch asset list
    print("\n[1/3] Fetching file list...", flush=True)
    assets = fetch_assets()
    print(f"  {len(assets)} files total", flush=True)

    # Per-subject summary
    subjects = {}
    for a in assets:
        subj = a["path"].split("/")[0]
        subjects.setdefault(subj, {"count": 0, "size": 0})
        subjects[subj]["count"] += 1
        subjects[subj]["size"] += a["size"]

    print(f"\  Per subject:", flush=True)
    for subj in sorted(subjects.keys()):
        info = subjects[subj]
        print(f"    {subj}: {info['count']} files, {info['size']/(1024**3):.2f} GB", flush=True)

    total_size_all = sum(a["size"] for a in assets)
    print(f"\n  Total size: {total_size_all/(1024**3):.2f} GB", flush=True)

    # Filter
    if args.subjects:
        sel = [f"sub-{s}" for s in args.subjects]
        assets_to_download = [a for a in assets if any(s in a["path"] for s in sel)]
        print(f"\n  Filtering subjects: {args.subjects}", flush=True)
    else:
        assets_to_download = assets

    total_files = len(assets_to_download)
    total_bytes = sum(a["size"] for a in assets_to_download)
    print(f"  Will download {total_files} files, {total_bytes/(1024**3):.2f} GB\n", flush=True)

    if args.dry_run:
        print("[dry-run] File list:", flush=True)
        for a in assets_to_download:
            print(f"  {a['path']} ({a['size']/(1024*1024):.1f} MB)", flush=True)
        return

    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # Save manifest
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "dandiset": DANDI_ID, "version": VERSION,
            "total_assets": len(assets), "selected": total_files,
            "assets": [{"path": a["path"], "size": a["size"], "asset_id": a["asset_id"]}
                       for a in assets_to_download],
        }, f, indent=2, ensure_ascii=False)
    print(f"  Manifest saved: {MANIFEST_PATH}", flush=True)

    # Download
    print(f"\n[2/3] Starting download ({args.workers} workers concurrent)...", flush=True)
    stats = {"downloaded": 0, "skipped": 0, "failed": 0, "done_bytes": 0}
    results = []
    start_time = time.time()

    # Start progress monitor thread
    stop_event = threading.Event()
    monitor = threading.Thread(
        target=progress_monitor,
        args=(stats, total_bytes, total_files, stop_event),
        daemon=True,
    )
    monitor.start()

    # Concurrent download
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(download_one, a, stats): a for a in assets_to_download}
        for fut in concurrent.futures.as_completed(futures):
            results.append(fut.result())

    stop_event.set()
    monitor.join()

    elapsed = time.time() - start_time

    # Verify
    print(f"\n[3/3] Verifying files...", flush=True)
    ok_count = sum(1 for r in results if r[0] == "ok")
    skip_count = sum(1 for r in results if r[0] == "skip")
    fail_count = sum(1 for r in results if r[0] == "fail")
    fail_files = [r[1] for r in results if r[0] == "fail"]

    # Actual disk verification
    on_disk = 0
    for a in assets_to_download:
        p = DOWNLOAD_DIR / a["path"]
        if p.exists() and p.stat().st_size == a["size"]:
            on_disk += 1

    print(f"\n{'='*60}", flush=True)
    print(f"Download complete!", flush=True)
    print(f"  Elapsed: {elapsed/60:.1f} minutes", flush=True)
    print(f"  Downloaded this run: {ok_count}", flush=True)
    print(f"  Skipped (already exist): {skip_count}", flush=True)
    print(f"  Failed: {fail_count}", flush=True)
    print(f"  Complete files on disk: {on_disk}/{total_files}", flush=True)
    print(f"  Directory: {DOWNLOAD_DIR}", flush=True)

    if fail_files:
        print(f"\n  Failed file list:", flush=True)
        for f in fail_files:
            print(f"    {f}", flush=True)
        print(f"\n  Re-run this script to resume downloading failed files", flush=True)
    else:
        print(f"\n  All files downloaded successfully!", flush=True)


if __name__ == "__main__":
    main()
