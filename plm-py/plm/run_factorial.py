"""
Run the 16 factorial configurations for Sobol analysis — CPU mode.

Usage:
    cd plm-py
    python plm/run_factorial.py

Outputs go to data/precomputed/factorial/
"""
import itertools
import time
import numpy as np
from pathlib import Path

from plm.propagation_3d_cpu import solve_3d_pe, FastConfig
from plm.types import (
    EventType,
    EVENT_FREQUENCIES, EVENT_SOURCE_DEPTHS, EVENT_MAX_RANGES,
    CALVING_LAT, CALVING_LON,
)
from plm.data import load_gebco, load_glorys, load_era5, load_dutkiewicz, load_nsidc

DATA_DIR = Path("data")
OUT_DIR = DATA_DIR / "precomputed" / "factorial"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Load datasets ──
print("Loading data...")
t0 = time.time()
gebco = load_gebco(str(DATA_DIR / "GEBCO_2025_200km.nc"))
glorys = load_glorys(str(DATA_DIR / "glorys12v1_ei.nc"))
era5 = load_era5(str(DATA_DIR / "era5_wind_ei_hourly.nc"))
dutkiewicz = load_dutkiewicz(str(DATA_DIR / "dutkiewicz_etal_seabed_lithology_v1.nc"))
nsidc = load_nsidc(str(DATA_DIR / "nsidc"))
print(f"Data loaded in {time.time() - t0:.1f}s")

# ── Configuration ──
event = EventType.LARGE_CALVING
month = 7
freq = EVENT_FREQUENCIES[event]
z_src = EVENT_SOURCE_DEPTHS[event]
max_range = EVENT_MAX_RANGES[event]

config = FastConfig()
bearings = list(range(0, 360, 15))  # 24 bearings

dr, dz, nr, nz = FastConfig.grid_params(freq, max_range)
print(f"\nEvent: {event.value}, freq: {freq} Hz, month: {month}")
print(f"Grid:  dr={dr:.1f}m  dz={dz:.1f}m  nr={nr}  nz={nz}")
print(f"Bearings: {len(bearings)}, max_range: {max_range/1000:.0f} km")
print(f"Depth: 0–{nz * dz:.0f}m at {dz:.1f}m steps")
print(f"\nRunning 16 factorial configurations on CPU...\n")

configs = list(itertools.product([False, True], repeat=4))
total_time = 0

for ci, (ssp, bathy, seabed, surface) in enumerate(configs):
    tag = f"{'S' if ssp else 's'}{'B' if bathy else 'b'}{'D' if seabed else 'd'}{'F' if surface else 'f'}"

    pv_path = OUT_DIR / f"planview_{event.value}_m{month:02d}_{tag}.npz"
    if pv_path.exists():
        print(f"  [{ci+1:2d}/16] {tag} — cached, skipping")
        continue

    print(f"  [{ci+1:2d}/16] {tag}: SSP={ssp} Bathy={bathy} Seabed={seabed} Surface={surface}")
    t1 = time.time()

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
        waveguide_bearings=bearings,
    )

    elapsed = time.time() - t1
    total_time += elapsed

    # Save planview
    np.savez_compressed(str(pv_path),
                        tl=result["planview_tl"].astype(np.float32),
                        ranges=result["ranges"].astype(np.float32),
                        toggles=np.array([ssp, bathy, seabed, surface]))

    # Save waveguides
    for wb in bearings:
        wg_path = OUT_DIR / f"waveguide_{event.value}_m{month:02d}_{tag}_{wb:03d}deg.npz"
        np.savez_compressed(str(wg_path),
                            tl=result["waveguides"][wb].astype(np.float32),
                            ranges=result["ranges"].astype(np.float32),
                            depth_grid=result["depth_grid"].astype(np.float32))

    remaining = (16 - ci - 1) * elapsed
    print(f"    Done in {elapsed:.0f}s.  Est. remaining: {remaining/60:.0f} min\n")

print(f"\nAll done. Total compute: {total_time/60:.1f} min")
print(f"Output: {OUT_DIR}")
