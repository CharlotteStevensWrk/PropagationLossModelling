"""
PLM Sobol Pipeline — M2 Mac Edition
====================================
Phase 1: Generate full factorial database (16 configs × N events × M months)
         Cache-aware — skips completed runs, resumes from where you left off.

Phase 2: Run Sobol sensitivity analysis on the factorial data.
         Only starts if Phase 1 is complete for the requested events.

Usage:
    cd plm-py
    nix develop .#sobol
    python plm/run_sobol.py
"""
from __future__ import annotations
import itertools
import time
import json
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

from plm.propagation_3d_mac import solve_3d_pe, FastConfig
from plm.types import (
    EventType,
    EVENT_FREQUENCIES, EVENT_SOURCE_DEPTHS, EVENT_MAX_RANGES,
    CALVING_LAT, CALVING_LON,
)
from plm.data import load_gebco, load_glorys, load_era5, load_dutkiewicz, load_nsidc


# ══════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════

DATA_DIR = Path("data")
OUT_DIR = DATA_DIR / "precomputed" / "thermal_crack2"

# Which events and months to process
EVENTS = [
    #EventType.LARGE_CALVING,
    #EventType.PRESSURE_RIDGE,
    #EventType.SMALL_CALVING,
    EventType.THERMAL_CRACK,
    #EventType.ICEBERG_ROLL,
]
MONTHS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

BEARINGS = list(range(0, 360, 15))  # 24 bearings
FACTORIAL_CONFIGS = list(itertools.product([False, True], repeat=4))[2:] # 16


def _tag(ssp, bathy, seabed, surface):
    return (f"{'S' if ssp else 's'}"
            f"{'B' if bathy else 'b'}"
            f"{'D' if seabed else 'd'}"
            f"{'F' if surface else 'f'}")


def _hms(seconds):
    """Format seconds as H:MM:SS."""
    return str(timedelta(seconds=int(seconds)))


# ══════════════════════════════════════════════════════════════
# Phase 1: Generate factorial database
# ══════════════════════════════════════════════════════════════

def phase1_generate(gebco, glorys, era5, dutkiewicz, nsidc):
    """Run all factorial PE configurations. Cache-aware."""

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    total_jobs = len(EVENTS) * len(MONTHS) * len(FACTORIAL_CONFIGS)
    completed = 0
    cached = 0
    failed = 0
    timings = []

    remaining = total_jobs

    print(f"\n{'='*70}")
    print(f"  PHASE 1: Factorial Database Generation")
    print(f"{'='*70}")
    print(f"  Events:       {len(EVENTS)}")
    print(f"  Months:       {len(MONTHS)} ({MONTHS})")
    print(f"  Configs:      {len(FACTORIAL_CONFIGS)} (2^4 full factorial)")
    print(f"  Total jobs:   {total_jobs}")
    print(f"  Cached:       {cached}")
    print(f"  Remaining:    {remaining}")
    print(f"  Bearings:     {len(BEARINGS)}")
    print(f"{'='*70}\n")

    if remaining == 0:
        print("  All jobs cached — Phase 1 complete.\n")
        return True

    t_phase1_start = time.perf_counter()
    job_idx = 0

    for ei, event in enumerate(EVENTS):
        freq = EVENT_FREQUENCIES[event]
        z_src = EVENT_SOURCE_DEPTHS[event]
        max_range = EVENT_MAX_RANGES[event]
        config = FastConfig()

        dr, dz, nr, nz = FastConfig.grid_params(freq, max_range)

        print(f"\n  ┌─ Event: {event.value} ({freq:.1f} Hz)")
        print(f"  │  Grid: dr={dr:.1f}m  dz={dz:.1f}m  nr={nr}  nz={nz}")
        print(f"  │  Range: {max_range/1000:.0f} km,  Depth: {nz*dz:.0f}m")

        for mi, month in enumerate(MONTHS):
            print(f"  │")
            print(f"  ├─ Month {month:02d}")

            for ci, (ssp, bathy, seabed, surface) in enumerate(FACTORIAL_CONFIGS):
                tag = _tag(ssp, bathy, seabed, surface)
                job_idx += 1

                pv_path = OUT_DIR / f"planview_{event.value}_m{month:02d}_{tag}.npz"
                if pv_path.exists():
                    completed += 1
                    continue

                global_pct = 100.0 * (completed + cached) / total_jobs
                print(f"  │  [{job_idx:4d}/{total_jobs}] {tag}"
                      f"  SSP={int(ssp)} B={int(bathy)} D={int(seabed)} F={int(surface)}"
                      f"  ({global_pct:.1f}% overall)")

                t_job_start = time.perf_counter()

                try:
                    result = solve_3d_pe(
                        freq=freq,
                        source_depth=z_src,
                        max_range=max_range,
                        use_ssp=ssp,
                        use_bathy=bathy,
                        use_seabed=seabed,
                        use_surface=surface,
                        gebco=gebco,
                        glorys=glorys,
                        era5=era5,
                        dutkiewicz=dutkiewicz,
                        nsidc=nsidc,
                        month=month,
                        config=config,
                        waveguide_bearings=BEARINGS,
                    )

                    # Save planview
                    np.savez_compressed(str(pv_path),
                                        tl=result["planview_tl"].astype(np.float32),
                                        ranges=result["ranges"].astype(np.float32),
                                        toggles=np.array([ssp, bathy, seabed, surface]))

                    # Save waveguides
                    for wb in BEARINGS:
                        wg_path = OUT_DIR / f"waveguide_{event.value}_m{month:02d}_{tag}_{wb:03d}deg.npz"
                        np.savez_compressed(str(wg_path),
                                            tl=result["waveguides"][wb].astype(np.float32),
                                            ranges=result["ranges"].astype(np.float32),
                                            depth_grid=result["depth_grid"].astype(np.float32))

                    t_job_elapsed = time.perf_counter() - t_job_start
                    timings.append(t_job_elapsed)
                    completed += 1

                    # ETA
                    avg_time = np.mean(timings)
                    jobs_left = remaining - len(timings)
                    eta = avg_time * jobs_left

                    print(f"      ✓ {t_job_elapsed:.1f}s"
                          f"  (avg={avg_time:.1f}s/job,"
                          f"  ETA={_hms(eta)},"
                          f"  {jobs_left} remaining)\n")

                except Exception as e:
                    failed += 1
                    print(f"      ✗ FAILED: {e}\n")

        print(f"  └─ {event.value} complete\n")

    t_phase1_elapsed = time.perf_counter() - t_phase1_start

    print(f"\n{'='*70}")
    print(f"  PHASE 1 SUMMARY")
    print(f"{'='*70}")
    print(f"  Total time:   {_hms(t_phase1_elapsed)}")
    print(f"  Completed:    {completed}")
    print(f"  Cached:       {cached}")
    print(f"  Failed:       {failed}")
    if timings:
        print(f"  Avg per job:  {np.mean(timings):.1f}s")
        print(f"  Min per job:  {np.min(timings):.1f}s")
        print(f"  Max per job:  {np.max(timings):.1f}s")
    print(f"  Output:       {OUT_DIR}")
    print(f"{'='*70}\n")

    # Save timing log
    log_path = OUT_DIR / "phase1_timing.json"
    log = {
        "timestamp": datetime.now().isoformat(),
        "total_s": t_phase1_elapsed,
        "completed": completed,
        "cached": cached,
        "failed": failed,
        "per_job_s": timings,
        "events": [e.value for e in EVENTS],
        "months": MONTHS,
    }
    with open(str(log_path), 'w') as f:
        json.dump(log, f, indent=2)
    print(f"  Timing log: {log_path}")

    return failed == 0


# ══════════════════════════════════════════════════════════════
# Phase 2: Sobol Analysis (placeholder — runs when data exists)
# ══════════════════════════════════════════════════════════════

def phase2_sobol():
    """Compute Sobol indices from factorial data."""

    print(f"\n{'='*70}")
    print(f"  PHASE 2: Sobol Sensitivity Analysis")
    print(f"{'='*70}")

    # Verify all data exists
    missing = 0
    for event in EVENTS:
        for month in MONTHS:
            for ssp, bathy, seabed, surface in FACTORIAL_CONFIGS:
                tag = _tag(ssp, bathy, seabed, surface)
                pv_path = OUT_DIR / f"planview_{event.value}_m{month:02d}_{tag}.npz"
                if not pv_path.exists():
                    missing += 1

    if missing > 0:
        print(f"\n  ✗ Phase 1 incomplete: {missing} files missing.")
        print(f"  Re-run to complete Phase 1 first.\n")
        return False

    print(f"  All factorial data present. Phase 2 ready.")
    print(f"  [Sobol computation not yet implemented — data is available for analysis]\n")

    # TODO: implement Sobol decomposition here
    # Load all 16 configs for each event-month
    # Compute S1, ST for SSP, Bathy, Seabed, Surface
    # Save results

    return True


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════

def main():
    print(f"\n{'#'*70}")
    print(f"  PLM Sobol Pipeline — M2 Mac Edition")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*70}")

    t_start = time.perf_counter()

    # ── Load datasets ──
    print(f"\n  Loading environmental datasets...")
    t_load = time.perf_counter()

    gebco = load_gebco(str(DATA_DIR / "GEBCO_2025_200km.nc"))
    print(f"    GEBCO:      loaded ({time.perf_counter() - t_load:.1f}s)")
    t_l = time.perf_counter()

    glorys = load_glorys(str(DATA_DIR / "glorys12v1_ei.nc"))
    print(f"    GLORYS:     loaded ({time.perf_counter() - t_l:.1f}s)")
    t_l = time.perf_counter()

    era5 = load_era5(str(DATA_DIR / "era5_wind_ei_hourly.nc"))
    print(f"    ERA5:       loaded ({time.perf_counter() - t_l:.1f}s)")
    t_l = time.perf_counter()

    dutkiewicz = load_dutkiewicz(str(DATA_DIR / "dutkiewicz_etal_seabed_lithology_v1.nc"))
    print(f"    Dutkiewicz: loaded ({time.perf_counter() - t_l:.1f}s)")
    t_l = time.perf_counter()

    nsidc = load_nsidc(str(DATA_DIR / "nsidc"))
    print(f"    NSIDC:      loaded ({time.perf_counter() - t_l:.1f}s)")

    t_load_total = time.perf_counter() - t_load
    print(f"    Total load: {t_load_total:.1f}s")

    # ── Phase 1 ──
    phase1_ok = phase1_generate(gebco, glorys, era5, dutkiewicz, nsidc)

    # ── Phase 2 (only if Phase 1 complete) ──
    if phase1_ok:
        phase2_sobol()
    else:
        print(f"\n  Skipping Phase 2 — Phase 1 had failures.")
        print(f"  Re-run to retry failed jobs (completed jobs are cached).\n")

    t_total = time.perf_counter() - t_start
    print(f"\n{'#'*70}")
    print(f"  Pipeline complete: {_hms(t_total)} total")
    print(f"{'#'*70}\n")


if __name__ == "__main__":
    main()
