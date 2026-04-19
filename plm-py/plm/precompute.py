"""
Module: precompute
Description: GPU precompute orchestrator for layer fields, timelapse broadband, surrogate training data, and global propagation extrapolation.
"""
from __future__ import annotations
import json
import numpy as np
from pathlib import Path
from .types import (
    EventType, LayerConfig, PE3DConfig, ScenarioDef,
    EVENT_FREQUENCIES, EVENT_SOURCE_DEPTHS, EVENT_MAX_RANGES,
    CALVING_LAT, CALVING_LON, RECEIVER_DEPTH,
    WAVEGUIDE_BEARINGS, MONTH_LABELS,
    GLOBAL_MAX_RANGE_M, GLOBAL_STEP_M, GLOBAL_SUBSAMPLE,
    ICEBERG_ROLL_VARIANTS,
)
from .sensitivity import (
    ELEPHANT_ISLAND_PARAMS, generate_lhs_samples,
    glq_frequencies, broadband_frequencies,
    fit_bearing_surrogates, sobol_from_surrogates,
    build_training_data_from_runs, serialise_surrogates,
)
from .propagation_3d import solve_3d_pe

DATA_DIR = Path("data")
PRECOMPUTED_DIR = DATA_DIR / "precomputed"
LAYERS_DIR = PRECOMPUTED_DIR / "layers"
TIMELAPSE_DIR = PRECOMPUTED_DIR / "timelapse"
SURROGATES_DIR = PRECOMPUTED_DIR / "surrogates"
GLOBAL_DIR = PRECOMPUTED_DIR / "global"


def run(gebco_path: str = None, glorys_path: str = None,
        era5_path: str = None, dutkiewicz_path: str = None,
        gebco_global_path: str = None, nsidc_path: str = None,
        months: list = None):

    if months is None:
        months = list(range(1, 13))

    for d in [PRECOMPUTED_DIR, LAYERS_DIR, TIMELAPSE_DIR, SURROGATES_DIR, GLOBAL_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    gebco = _load_if_exists(gebco_path, "gebco")
    glorys = _load_if_exists(glorys_path, "glorys")
    era5 = _load_if_exists(era5_path, "era5")
    dutkiewicz = _load_if_exists(dutkiewicz_path, "dutkiewicz")
    nsidc = _load_nsidc_data(nsidc_path)

    missing = []
    if gebco is None:
        missing.append("GEBCO (required for L2+ bathymetry)")
    if glorys is None:
        missing.append("GLORYS (required for L1+ sound speed)")
    if era5 is None:
        missing.append("ERA5 (required for L4 surface scattering)")
    if missing:
        for m in missing:
            print(f"  FATAL: {m}")
        raise RuntimeError(
            "Cannot precompute: missing required datasets. "
            "Place data files in data/ or specify paths via CLI.")

    print("=== Phase 1: Layer fields ===")
    _write_index(months, era5, glorys=glorys)
    _run_layer_fields(gebco, glorys, era5, dutkiewicz, nsidc, months)
    _run_iceberg_roll_variants(gebco, glorys, era5, dutkiewicz, nsidc, months)

    print("=== Phase 2: Timelapse broadband ===")
    _run_timelapse(gebco, glorys, era5, dutkiewicz, nsidc, months)

    print("=== Phase 3: Surrogate training ===")
    _run_surrogates(gebco, glorys, era5, dutkiewicz, nsidc, months)

    print("=== Phase 4: Global propagation ===")
    gebco_global = _load_gebco_global(gebco_global_path)
    if gebco_global is not None:
        _run_global(gebco_global, months)
    else:
        print("  Skipped: no global GEBCO provided.")
        print("  Supply via --gebco-global or place GEBCO*global*.nc in data/")

    _write_index(months, era5, has_global=(gebco_global is not None), glorys=glorys)
    print("=== Precompute complete ===")


def _run_layer_fields(gebco, glorys, era5, dutkiewicz, nsidc, months):
    total = len(EventType) * len(months) * len(LayerConfig)
    count = 0

    for event in EventType:
        freq = EVENT_FREQUENCIES[event]
        z_src = EVENT_SOURCE_DEPTHS[event]
        max_range = EVENT_MAX_RANGES[event]

        for month in months:
            for layer in LayerConfig:
                count += 1
                tag = f"{event.value}_m{month:02d}_L{layer.value}"

                pv_path = LAYERS_DIR / f"planview_{tag}.npz"
                wg_paths = [
                    LAYERS_DIR / f"waveguide_{tag}_{wb:03d}deg.npz"
                    for wb in WAVEGUIDE_BEARINGS]
                if pv_path.exists() and all(p.exists() for p in wg_paths):
                    print(f"  [{count}/{total}] {tag} (cached)")
                    continue

                print(f"  [{count}/{total}] {tag}")

                result = solve_3d_pe(
                    freq=freq,
                    source_depth=z_src,
                    max_range=max_range,
                    layer=layer,
                    gebco=gebco,
                    glorys=glorys,
                    era5=era5,
                    dutkiewicz=dutkiewicz,
                    nsidc=nsidc,
                    month=month,
                    waveguide_bearings=WAVEGUIDE_BEARINGS,
                )

                pv_path = LAYERS_DIR / f"planview_{tag}.npz"
                np.savez_compressed(str(pv_path),
                                    tl=result["planview_tl"].astype(np.float32),
                                    ranges=result["ranges"].astype(np.float32))

                for wb in WAVEGUIDE_BEARINGS:
                    wg_path = LAYERS_DIR / f"waveguide_{tag}_{wb:03d}deg.npz"
                    np.savez_compressed(str(wg_path),
                                        tl=result["waveguides"][wb].astype(np.float32),
                                        ranges=result["ranges"].astype(np.float32),
                                        depth_grid=result["depth_grid"].astype(np.float32))


def _run_iceberg_roll_variants(gebco, glorys, era5, dutkiewicz, nsidc, months):
    z_src = EVENT_SOURCE_DEPTHS[EventType.ICEBERG_ROLL]
    max_range = EVENT_MAX_RANGES[EventType.ICEBERG_ROLL]

    total = len(ICEBERG_ROLL_VARIANTS) * len(months) * len(LayerConfig)
    count = 0

    for variant_freq, freq_tag, freq_label in ICEBERG_ROLL_VARIANTS:
        for month in months:
            for layer in LayerConfig:
                count += 1
                tag = f"iceberg_roll_{freq_tag}_m{month:02d}_L{layer.value}"

                pv_path = LAYERS_DIR / f"planview_{tag}.npz"
                wg_paths = [
                    LAYERS_DIR / f"waveguide_{tag}_{wb:03d}deg.npz"
                    for wb in WAVEGUIDE_BEARINGS]
                if pv_path.exists() and all(p.exists() for p in wg_paths):
                    print(f"  [{count}/{total}] {tag} (cached)")
                    continue

                print(f"  [{count}/{total}] {tag}")

                result = solve_3d_pe(
                    freq=variant_freq,
                    source_depth=z_src,
                    max_range=max_range,
                    layer=layer,
                    gebco=gebco,
                    glorys=glorys,
                    era5=era5,
                    dutkiewicz=dutkiewicz,
                    nsidc=nsidc,
                    month=month,
                    waveguide_bearings=WAVEGUIDE_BEARINGS,
                )

                np.savez_compressed(str(pv_path),
                                    tl=result["planview_tl"].astype(np.float32),
                                    ranges=result["ranges"].astype(np.float32))

                for wb in WAVEGUIDE_BEARINGS:
                    wg_path = LAYERS_DIR / f"waveguide_{tag}_{wb:03d}deg.npz"
                    np.savez_compressed(str(wg_path),
                                        tl=result["waveguides"][wb].astype(np.float32),
                                        ranges=result["ranges"].astype(np.float32),
                                        depth_grid=result["depth_grid"].astype(np.float32))


def _run_timelapse(gebco, glorys, era5, dutkiewicz, nsidc, months):
    layer = LayerConfig.L4_SURFACE
    n_freqs = 3
    freq_cap = 500.0
    total = len(EventType) * len(months)
    count = 0

    for event in EventType:
        z_src = EVENT_SOURCE_DEPTHS[event]
        max_range = EVENT_MAX_RANGES[event]
        freqs = broadband_frequencies(event, n_freqs=n_freqs,
                                      freq_cap=freq_cap)

        for month in months:
            count += 1

            all_cached = True
            for fi in range(len(freqs)):
                tag = f"{event.value}_m{month:02d}_f{fi}"
                if not (TIMELAPSE_DIR / f"planview_{tag}.npz").exists():
                    all_cached = False
                    break
                if not (TIMELAPSE_DIR / f"waveguide_{tag}_000deg.npz").exists():
                    all_cached = False
                    break
            if all_cached:
                print(f"  [{count}/{total}] timelapse {event.value} m{month:02d} (cached)")
                continue

            print(f"  [{count}/{total}] timelapse {event.value} m{month:02d}")

            for fi, freq in enumerate(freqs):
                tag = f"{event.value}_m{month:02d}_f{fi}"

                result = solve_3d_pe(
                    freq=freq,
                    source_depth=z_src,
                    max_range=max_range,
                    layer=layer,
                    gebco=gebco,
                    glorys=glorys,
                    era5=era5,
                    dutkiewicz=dutkiewicz,
                    nsidc=nsidc,
                    month=month,
                    waveguide_bearings=[0],
                    return_complex=True,
                )

                pv_path = TIMELAPSE_DIR / f"planview_{tag}.npz"
                np.savez_compressed(str(pv_path),
                                    tl=result["planview_tl"].astype(np.float32),
                                    complex_field=result["planview_complex"].astype(np.complex64),
                                    ranges=result["ranges"].astype(np.float32),
                                    freq=np.float32(freq))

                wg_path = TIMELAPSE_DIR / f"waveguide_{tag}_000deg.npz"
                np.savez_compressed(str(wg_path),
                                    tl=result["waveguides"][0].astype(np.float32),
                                    ranges=result["ranges"].astype(np.float32),
                                    depth_grid=result["depth_grid"].astype(np.float32),
                                    freq=np.float32(freq))


def _run_surrogates(gebco, glorys, era5, dutkiewicz, nsidc, months):
    surr_path = SURROGATES_DIR / "surrogates_3dpe.pkl"
    if surr_path.exists():
        print("  surrogates_3dpe.pkl (cached)")
        return

    space = ELEPHANT_ISLAND_PARAMS
    n_samples = 96
    freq_cap = 500.0
    samples = generate_lhs_samples(space, n_samples=n_samples)
    layer = LayerConfig.L4_SURFACE

    all_pe_results = []
    all_samples_expanded = []

    ref_month = 7

    for event in EventType:
        z_src_nominal = EVENT_SOURCE_DEPTHS[event]
        max_range = EVENT_MAX_RANGES[event]
        freqs = glq_frequencies(event, n_nodes=3, freq_cap=freq_cap)

        for freq in freqs:
            for si, sample in enumerate(samples):
                delta_t, delta_s, z_src, seabed_s, wind_s, ice_b = sample

                print(f"  surrogate {event.value} f={freq:.1f} sample {si+1}/{n_samples}")

                result = solve_3d_pe(
                    freq=freq,
                    source_depth=z_src,
                    max_range=max_range,
                    layer=layer,
                    gebco=gebco,
                    glorys=glorys,
                    era5=era5,
                    dutkiewicz=dutkiewicz,
                    nsidc=nsidc,
                    month=ref_month,
                    waveguide_bearings=[0],
                    delta_t=delta_t,
                    delta_s=delta_s,
                    seabed_scale=seabed_s,
                    wind_scale=wind_s,
                    ice_bias=ice_b,
                )

                all_pe_results.append(result)
                all_samples_expanded.append(sample)

    samples_array = np.array(all_samples_expanded)
    training = build_training_data_from_runs(all_pe_results, samples_array)

    print("  Fitting PCE surrogates...")
    surrogates = fit_bearing_surrogates(training, space, order=3)

    print("  Computing Sobol indices...")
    sobol_results = sobol_from_surrogates(surrogates, space, n_mc=1024)

    serialise_surrogates(surrogates, sobol_results, str(surr_path))
    print(f"  Saved to {surr_path}")


def _run_global(gebco_global, months):
    from .global_propagation import extract_global_transects, march_global

    depths_path = GLOBAL_DIR / "global_depths.npz"
    if depths_path.exists():
        print("  Global depths (cached)")
        cached = np.load(str(depths_path))
        global_ranges = cached["ranges"].astype(np.float64)
        global_depths = cached["depths"]
    else:
        print("  Extracting global transects...")
        global_ranges, global_depths = extract_global_transects(
            gebco_global, CALVING_LAT, CALVING_LON,
            GLOBAL_MAX_RANGE_M, GLOBAL_STEP_M)
        np.savez_compressed(str(depths_path),
                            ranges=global_ranges.astype(np.float32),
                            depths=global_depths)
        print(f"  Saved {depths_path}")
        global_ranges = global_ranges.astype(np.float64)

    total = len(EventType) * len(months)
    count = 0

    for event in EventType:
        freq = EVENT_FREQUENCIES[event]

        for month in months:
            count += 1
            tag = f"{event.value}_m{month:02d}"
            out_path = GLOBAL_DIR / f"global_{tag}.npz"

            if out_path.exists():
                print(f"  [{count}/{total}] global {tag} (cached)")
                continue

            pv_path = LAYERS_DIR / f"planview_{event.value}_m{month:02d}_L4.npz"
            if not pv_path.exists():
                print(f"  [{count}/{total}] global {tag} skipped: L4 planview not found")
                continue

            print(f"  [{count}/{total}] global {tag}")

            pv_data = np.load(str(pv_path))
            boundary_tl = pv_data["tl"][-1, :].astype(np.float64)
            boundary_range = float(pv_data["ranges"][-1])

            ir_start = int(np.searchsorted(global_ranges, boundary_range))
            march_ranges = global_ranges[ir_start:]
            march_depths = global_depths[ir_start:]

            tl = march_global(
                boundary_tl, boundary_range, freq,
                march_ranges, march_depths)

            np.savez_compressed(str(out_path),
                                tl=tl,
                                ranges=march_ranges.astype(np.float32),
                                boundary_tl=boundary_tl.astype(np.float32),
                                boundary_range=np.float32(boundary_range))

    print("  Global phase complete")


def _write_index(months, era5, has_global=False, glorys=None):
    from .data import era5_wind_at
    monthly_wind = {}
    for m in months:
        monthly_wind[str(m)] = era5_wind_at(era5, CALVING_LAT, CALVING_LON, m)

    monthly_env = {}
    if glorys is not None:
        from .data import glorys_ssp_at
        from .physics import mackenzie_speed
        ref_month = 7
        ref_ssp = glorys_ssp_at(glorys, CALVING_LAT, CALVING_LON, ref_month)
        ref_c_mean = float(np.mean(ref_ssp.speeds[:5]))

        glat = glorys["lat"]
        glon = glorys["lon"]
        ilat = int(np.clip(np.searchsorted(glat, CALVING_LAT), 0, len(glat) - 1))
        ilon = int(np.clip(np.searchsorted(glon, CALVING_LON), 0, len(glon) - 1))

        for m in months:
            tidx = np.where(glorys["months"] == m)[0]
            if len(tidx) == 0:
                continue
            tidx = tidx[0]
            t_prof = glorys["temperature"][tidx, :5, ilat, ilon]
            s_prof = glorys["salinity"][tidx, :5, ilat, ilon]
            valid = np.isfinite(t_prof) & np.isfinite(s_prof)
            if not np.any(valid):
                continue
            t_mean = float(np.mean(t_prof[valid]))
            s_mean = float(np.mean(s_prof[valid]))

            ref_t = glorys["temperature"][
                np.where(glorys["months"] == ref_month)[0][0], :5, ilat, ilon]
            ref_s = glorys["salinity"][
                np.where(glorys["months"] == ref_month)[0][0], :5, ilat, ilon]
            ref_valid = np.isfinite(ref_t) & np.isfinite(ref_s)
            ref_t_mean = float(np.mean(ref_t[ref_valid]))
            ref_s_mean = float(np.mean(ref_s[ref_valid]))

            delta_t = round(t_mean - ref_t_mean, 3)
            delta_s = round(s_mean - ref_s_mean, 3)

            monthly_env[str(m)] = {
                "T_mean": round(t_mean, 3),
                "S_mean": round(s_mean, 3),
                "delta_T": delta_t,
                "delta_S": delta_s,
                "wind": monthly_wind.get(str(m), 10.0),
            }

    index = {
        "events": [e.value for e in EventType],
        "months": months,
        "layers": [l.value for l in LayerConfig],
        "waveguide_bearings": WAVEGUIDE_BEARINGS,
        "n_timelapse_freqs": 3,
        "monthly_wind": monthly_wind,
        "monthly_env": monthly_env,
        "has_global": has_global,
        "global_max_range_km": int(GLOBAL_MAX_RANGE_M / 1000),
        "global_step_km": int(GLOBAL_STEP_M / 1000),
        "iceberg_roll_variants": [
            {"freq": f, "tag": t, "label": l}
            for f, t, l in ICEBERG_ROLL_VARIANTS
        ],
    }
    index_path = PRECOMPUTED_DIR / "index.json"
    with open(str(index_path), "w") as f:
        json.dump(index, f, indent=2)
    print(f"  Index written to {index_path}")


def _load_nsidc_data(filepath):
    nsidc_dir = None
    if filepath is not None:
        nsidc_dir = filepath
    else:
        candidate = DATA_DIR / "nsidc"
        if candidate.is_dir():
            nsidc_dir = str(candidate)

    if nsidc_dir is None:
        print("  Warning: no NSIDC data found in data/nsidc/")
        return None

    from .data import load_nsidc
    print(f"  Loading NSIDC: {nsidc_dir}")
    result = load_nsidc(nsidc_dir)
    if "grids" in result:
        months_loaded = sorted(result["grids"].keys())
        print(f"  NSIDC months: {months_loaded}")
        return result
    else:
        raise RuntimeError(
            f"NSIDC directory {nsidc_dir} exists but no concentration "
            f"grids could be loaded. Check file format and dependencies.")


def _load_gebco_global(filepath):
    if filepath is not None:
        from .data import load_gebco_global
        try:
            print(f"  Loading global GEBCO: {filepath}")
            return load_gebco_global(filepath, subsample=GLOBAL_SUBSAMPLE)
        except Exception as e:
            print(f"  Warning: failed to load global GEBCO: {e}")
            return None

    candidates = list(DATA_DIR.glob("GEBCO*global*.nc"))
    if not candidates:
        return None

    from .data import load_gebco_global
    filepath = str(candidates[0])
    try:
        print(f"  Loading global GEBCO: {filepath}")
        return load_gebco_global(filepath, subsample=GLOBAL_SUBSAMPLE)
    except Exception as e:
        print(f"  Warning: failed to load global GEBCO: {e}")
        return None


def _load_if_exists(filepath, loader_name):
    if filepath is None:
        candidates = {
            "gebco": [p for p in DATA_DIR.glob("GEBCO*.nc")
                      if "global" not in p.name.lower()],
            "glorys": list(DATA_DIR.glob("glorys*.nc")),
            "era5": list(DATA_DIR.glob("era5*.nc")),
            "dutkiewicz": list(DATA_DIR.glob("dutkiewicz*.nc")),
        }
        found = candidates.get(loader_name, [])
        if found:
            filepath = str(found[0])
        else:
            print(f"  Warning: no {loader_name} data found in data/")
            return None

    from . import data
    loaders = {
        "gebco": data.load_gebco,
        "glorys": data.load_glorys,
        "era5": data.load_era5,
        "dutkiewicz": data.load_dutkiewicz,
    }
    loader = loaders.get(loader_name)
    if loader is None:
        return None
    try:
        print(f"  Loading {loader_name}: {filepath}")
        return loader(filepath)
    except Exception as e:
        print(f"  Warning: failed to load {loader_name}: {e}")
        return None
