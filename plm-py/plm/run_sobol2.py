"""
PLM Sobol Pipeline — M2 Mac Edition
====================================
Phase 2: Depth-resolved Sobol sensitivity analysis via ANOVA
         on 2^4 factorial x 12 months waveguide data.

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

from plm.types import (
    EventType,
    EVENT_FREQUENCIES, EVENT_SOURCE_DEPTHS, EVENT_MAX_RANGES,
)


# ══════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════

DATA_DIR = Path("data")
OUT_DIR = DATA_DIR / "precomputed" / "allfactorial"

EVENTS = [
    EventType.LARGE_CALVING,
    EventType.PRESSURE_RIDGE,
    EventType.ICEBERG_ROLL,
    EventType.SMALL_CALVING

]
MONTHS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
BEARINGS_WG = list(range(0, 360, 15))

ALL_CONFIGS = list(itertools.product([False, True], repeat=4))
FACTOR_NAMES = ['SSP', 'Bathy', 'Seabed', 'Surface', 'Season']
MECH_NAMES = ['SSP', 'Bathy', 'Seabed', 'Surface']


def _tag(ssp, bathy, seabed, surface):
    return f"{int(ssp)}{int(bathy)}{int(seabed)}{int(surface)}"


def _hms(seconds):
    return str(timedelta(seconds=int(seconds)))


# ══════════════════════════════════════════════════════════════
# Phase 2: Depth-Resolved Sobol via ANOVA
# ══════════════════════════════════════════════════════════════

def phase2_sobol():
    """Compute Sobol indices from factorial waveguide data.

    Five factors: SSP, Bathy, Seabed, Surface (binary), Month (12-level).
    Depth-resolved via waveguide files.
    """

    print(f"\n{'='*70}")
    print(f"  PHASE 2: Depth-Resolved Sobol (ANOVA on 2^4 x 12 months)")
    print(f"{'='*70}")

    t_phase2_start = time.perf_counter()

    CONFIGS = ALL_CONFIGS

    # ── Verify files exist ──
    print(f"  Checking waveguide files...")
    missing = 0
    total_expected = len(EVENTS) * len(MONTHS) * len(CONFIGS) * len(BEARINGS_WG)
    for event in EVENTS:
        for month in MONTHS:
            for cfg in CONFIGS:
                tag = _tag(*cfg)
                for bearing in BEARINGS_WG:
                    wg_path = OUT_DIR / f"waveguide_{event.value}_m{month:02d}_{tag}_{bearing:03d}deg.npz"
                    if not wg_path.exists():
                        missing += 1

    if missing > 0:
        print(f"\n  x {missing}/{total_expected} waveguide files missing.")
        print(f"  Complete Phase 1 first.\n")
        return False

    print(f"  All {total_expected} waveguide files present.")

    # ── Process each event ──
    all_sobol = {}

    for event in EVENTS:
        ev = event.value
        freq = EVENT_FREQUENCIES[event]
        max_range = EVENT_MAX_RANGES[event]

        print(f"\n  +-- {ev} ({freq:.1f} Hz)")

        # Load one file to get grid dimensions
        sample_tag = _tag(*CONFIGS[0])
        sample_path = OUT_DIR / f"waveguide_{ev}_m01_{sample_tag}_{BEARINGS_WG[0]:03d}deg.npz"
        sample = np.load(str(sample_path))
        ranges = sample['ranges']
        depth_grid = sample['depth_grid']
        n_ranges = len(ranges)
        n_depths = len(depth_grid)
        n_bearings = len(BEARINGS_WG)

        print(f"  |  Ranges: {n_ranges} pts ({ranges[0]:.0f}-{ranges[-1]:.0f}m)")
        print(f"  |  Depths: {n_depths} pts ({depth_grid[0]:.0f}-{depth_grid[-1]:.0f}m)")
        print(f"  |  Bearings: {n_bearings}")

        # Pick target ranges for analysis
        target_ranges_m = [30000.0, 100000.0, 200000.0]
        target_ranges_m = [r for r in target_ranges_m if r <= ranges[-1] + 2000.0]
        range_indices = [int(np.argmin(np.abs(ranges - r))) for r in target_ranges_m]

        range_labels = [f"{r/1000:.0f}km" for r in target_ranges_m]
        print(f"  |  Eval ranges: {range_labels}")

        # ── Load TL at target ranges ──
        t_load = time.perf_counter()

        n_cfgs = len(CONFIGS)
        n_months = len(MONTHS)
        n_tgt = len(range_indices)

        tl_data = np.zeros((n_cfgs, n_months, n_bearings, n_tgt, n_depths), dtype=np.float32)

        files_loaded = 0
        for ci, cfg in enumerate(CONFIGS):
            tag = _tag(*cfg)
            for mi, month in enumerate(MONTHS):
                for bi, bearing in enumerate(BEARINGS_WG):
                    wg_path = OUT_DIR / f"waveguide_{ev}_m{month:02d}_{tag}_{bearing:03d}deg.npz"
                    d = np.load(str(wg_path))
                    tl_full = d['tl']
                    for ri, ridx in enumerate(range_indices):
                        tl_data[ci, mi, bi, ri, :] = tl_full[ridx, :]
                    files_loaded += 1

            if (ci + 1) % 4 == 0:
                print(f"  |  Loaded {ci+1}/{n_cfgs} configs ({files_loaded} files, "
                      f"{time.perf_counter() - t_load:.1f}s)", flush=True)

        tl_data = np.clip(tl_data, 0, 250)

        print(f"  |  All data loaded: {files_loaded} files in {time.perf_counter() - t_load:.1f}s")
        print(f"  |  Array shape: {tl_data.shape}")

        # ── ANOVA decomposition at each target range ──
        t_anova = time.perf_counter()
        event_results = {}

        for ri, (ridx, range_m) in enumerate(zip(range_indices, target_ranges_m)):
            range_km = range_m / 1000.0
            print(f"  |")
            print(f"  +-- Range: {range_km:.0f} km")

            # tl at this range: (n_cfgs, n_months, n_bearings, n_depths)
            tl = tl_data[:, :, :, ri, :]

            cfg_arr = np.array(CONFIGS, dtype=np.float64)  # (16, 4)

            # Grand mean and total variance across configs and months
            grand_mean = np.mean(tl, axis=(0, 1))
            total_var = np.var(tl, axis=(0, 1))
            safe_total_var = np.maximum(total_var, 1e-30)
            

            # ── Main effects of mechanisms ──
            main_effects = {}
            s1_var = {}
            for fi, fname in enumerate(MECH_NAMES):
                on_mask = cfg_arr[:, fi] == 1
                off_mask = ~on_mask

                mean_on = np.mean(tl[on_mask, :, :, :], axis=(0, 1))
                mean_off = np.mean(tl[off_mask, :, :, :], axis=(0, 1))

                effect = mean_on - mean_off
                main_effects[fname] = effect
                s1_var[fname] = effect ** 2 / 4.0

            # ── Seasonal harmonics (replaces discrete month) ──
            # Project monthly means onto sin(2πm/12) and cos(2πm/12)
            month_indices = np.arange(len(MONTHS), dtype=np.float64)
            sin_basis = np.sin(2 * np.pi * month_indices / 12.0)
            cos_basis = np.cos(2 * np.pi * month_indices / 12.0)

            # For each (config, bearing, depth), fit sin+cos to the 12 monthly TL values
            # tl shape: (n_cfgs, n_months, n_bearings, n_depths)

            # Monthly means across configs: (n_months, n_bearings, n_depths)
            month_means = np.mean(tl, axis=0)
            grand_monthly = np.mean(month_means, axis=0, keepdims=True)  # (1, n_bearings, n_depths)
            month_centered = month_means - grand_monthly  # (n_months, n_bearings, n_depths)

            # Project onto harmonics: beta_sin, beta_cos at each (bearing, depth)
            # beta_sin = (2/N) * sum(y_m * sin_m),  beta_cos = (2/N) * sum(y_m * cos_m)
            N_m = len(MONTHS)
            beta_sin = (2.0 / N_m) * np.einsum('m,mbd->bd', sin_basis, month_centered)
            beta_cos = (2.0 / N_m) * np.einsum('m,mbd->bd', cos_basis, month_centered)

            # Variance explained by harmonics: (amplitude^2) / 2 for each harmonic pair
            seasonal_var = (beta_sin ** 2 + beta_cos ** 2) / 2.0
            s1_var['Season'] = seasonal_var

            # Seasonal amplitude and phase (for reporting)
            seasonal_amplitude = np.sqrt(beta_sin ** 2 + beta_cos ** 2)
            seasonal_phase = np.arctan2(beta_sin, beta_cos) * 12.0 / (2 * np.pi)  # peak month

            # ── Mechanism x Season interactions ──
            # Does each mechanism's effect vary sinusoidally with month?
            interaction_var_mech_season = {}
            for fi, fname in enumerate(MECH_NAMES):
                on_mask = cfg_arr[:, fi] == 1
                off_mask = ~on_mask

                # Effect per month: (n_months, n_bearings, n_depths)
                effect_per_month = (np.mean(tl[on_mask, :, :, :], axis=0)
                                  - np.mean(tl[off_mask, :, :, :], axis=0))
                effect_centered = effect_per_month - np.mean(effect_per_month, axis=0, keepdims=True)

                # Project effect variation onto harmonics
                b_sin = (2.0 / N_m) * np.einsum('m,mbd->bd', sin_basis, effect_centered)
                b_cos = (2.0 / N_m) * np.einsum('m,mbd->bd', cos_basis, effect_centered)

                int_var = (b_sin ** 2 + b_cos ** 2) / 2.0
                interaction_var_mech_season[f'{fname}xSeason'] = int_var / safe_total_var
                
            # ── Mechanism x Mechanism interactions ──
            interaction_var_mech_mech = {}
            pairs = list(itertools.combinations(range(4), 2))
            for i, j in pairs:
                fi_name = MECH_NAMES[i]
                fj_name = MECH_NAMES[j]
                pair_name = f"{fi_name}x{fj_name}"

                both_on = np.array([cfg[i] and cfg[j] for cfg in CONFIGS])
                i_on_j_off = np.array([cfg[i] and not cfg[j] for cfg in CONFIGS])
                i_off_j_on = np.array([not cfg[i] and cfg[j] for cfg in CONFIGS])
                both_off = np.array([not cfg[i] and not cfg[j] for cfg in CONFIGS])

                int_effect = (np.mean(tl[both_on], axis=(0, 1))
                            - np.mean(tl[i_on_j_off], axis=(0, 1))
                            - np.mean(tl[i_off_j_on], axis=(0, 1))
                            + np.mean(tl[both_off], axis=(0, 1)))

                interaction_var_mech_mech[pair_name] = (int_effect ** 2 / 4.0) / safe_total_var

            # ── Sobol S1 ──
            safe_total_var = np.maximum(total_var, 1e-30)

            S1 = {}
            for fi, fname in enumerate(MECH_NAMES):
                S1[fname] = s1_var[fname] / safe_total_var
            S1['Season'] = seasonal_var / safe_total_var

            # ── Sobol ST (correct: E[Var(Y|X~i)] / Var(Y)) ──
            ST = {}
            for fi, fname in enumerate(MECH_NAMES):
                conditional_vars = []
                for ci_idx, cfg in enumerate(CONFIGS):
                    if cfg[fi] == False:
                        partner = list(cfg)
                        partner[fi] = True
                        partner = tuple(partner)
                        if partner in CONFIGS:
                            pi_idx = CONFIGS.index(partner)
                            diff = tl[pi_idx] - tl[ci_idx]
                            conditional_vars.append(diff ** 2 / 4.0)

                if conditional_vars:
                    e_var = np.mean(np.array(conditional_vars), axis=(0, 1))
                else:
                    e_var = np.zeros_like(total_var)

                ST[fname] = e_var / safe_total_var

            # ST for Month
            month_cond_vars = []
            for ci_idx in range(len(CONFIGS)):
                month_cond_vars.append(np.var(tl[ci_idx], axis=0))
            ST['Season'] = np.mean(np.array(month_cond_vars), axis=0) / safe_total_var

            # ── Depth-resolved summary ──
            active = total_var > 1.0
            active_bearings = np.any(active, axis=1)

            s1_by_depth = {}
            st_by_depth = {}
            for fname in FACTOR_NAMES:
                vals = S1[fname][active_bearings, :]
                s1_by_depth[fname] = np.mean(vals, axis=0)
                vals_t = ST[fname][active_bearings, :]
                st_by_depth[fname] = np.mean(vals_t, axis=0)

            # Print depth profile
            sample_depths = [0, 50, 150, 500, 1000, 2000, 4000]
            print(f"  |  {'Depth':>7}  {'S1_SSP':>7} {'S1_Bath':>8} {'S1_Sbed':>8} {'S1_Surf':>8} {'S1_Ses':>7}  |  {'ST_SSP':>7} {'ST_Bath':>8} {'ST_Sbed':>8} {'ST_Surf':>8} {'ST_Mon':>7}")
            print(f"  |  {'_'*100}")

            for target_d in sample_depths:
                if target_d > depth_grid[-1]:
                    continue
                di = int(np.argmin(np.abs(depth_grid - target_d)))
                actual_d = depth_grid[di]

                s1_row = [s1_by_depth[f][di] for f in FACTOR_NAMES]
                st_row = [st_by_depth[f][di] for f in FACTOR_NAMES]

                print(f"  |  {actual_d:6.0f}m"
                      f"  {s1_row[0]:>7.3f} {s1_row[1]:>8.3f} {s1_row[2]:>8.3f}"
                      f" {s1_row[3]:>8.3f} {s1_row[4]:>7.3f}"
                      f"  |  {st_row[0]:>7.3f} {st_row[1]:>8.3f} {st_row[2]:>8.3f}"
                      f" {st_row[3]:>8.3f} {st_row[4]:>7.3f}")

            # Store results
            range_key = f"{range_km:.0f}km"
            event_results[range_key] = {
                'S1': {k: v.tolist() for k, v in S1.items()},
                'ST': {k: v.tolist() for k, v in ST.items()},
                's1_by_depth': {k: v.tolist() for k, v in s1_by_depth.items()},
                'st_by_depth': {k: v.tolist() for k, v in st_by_depth.items()},
                'main_effects_dB': {k: np.mean(v[active_bearings], axis=0).tolist()
                                    for k, v in main_effects.items()},
                'depth_grid': depth_grid.tolist(),
                'bearings': BEARINGS_WG,
                'interaction_var_mech_season': {k: np.mean(v[active_bearings], axis=0).tolist()
                                               for k, v in interaction_var_mech_season.items()},
            }

        all_sobol[ev] = event_results
        print(f"  |  ANOVA: {time.perf_counter() - t_anova:.1f}s")
        print(f"  +-- {ev} complete")

    # ── Cross-event summary ──
    print(f"\n  {'='*70}")
    print(f"  CROSS-EVENT SUMMARY (mean across depths and active bearings)")
    print(f"  {'='*70}")
    print(f"  {'Event':<22} {'Freq':>5}  {'S1_SSP':>7} {'S1_Bath':>8} {'S1_Sbed':>8} {'S1_Surf':>8} {'S1_Ses':>7}  {'ST_SSP':>7} {'ST_Bath':>8} {'ST_Sbed':>8} {'ST_Surf':>8} {'ST_Mon':>7}")
    print(f"  {'_'*120}")

    for event in EVENTS:
        ev = event.value
        freq = EVENT_FREQUENCIES[event]
        if ev not in all_sobol:
            continue

        all_s1 = {k: [] for k in FACTOR_NAMES}
        all_st = {k: [] for k in FACTOR_NAMES}
        for range_key, rd in all_sobol[ev].items():
            for k in FACTOR_NAMES:
                all_s1[k].append(np.mean(rd['s1_by_depth'][k]))
                all_st[k].append(np.mean(rd['st_by_depth'][k]))

        s1_mean = {k: np.mean(v) for k, v in all_s1.items()}
        st_mean = {k: np.mean(v) for k, v in all_st.items()}

        print(f"  {ev:<22} {freq:>4.0f}Hz"
              f"  {s1_mean['SSP']:>7.3f} {s1_mean['Bathy']:>8.3f}"
              f" {s1_mean['Seabed']:>8.3f} {s1_mean['Surface']:>8.3f}"
              f" {s1_mean['Season']:>7.3f}"
              f"  {st_mean['SSP']:>7.3f} {st_mean['Bathy']:>8.3f}"
              f" {st_mean['Seabed']:>8.3f} {st_mean['Surface']:>8.3f}"
              f" {st_mean['Season']:>7.3f}")

    # ── Save ──
    save_path = OUT_DIR / "sobol_depth_resolved.json"
    with open(str(save_path), 'w') as f:
        json.dump(all_sobol, f, indent=2)

    t_phase2_elapsed = time.perf_counter() - t_phase2_start
    print(f"\n  Phase 2 complete: {t_phase2_elapsed:.1f}s")
    print(f"  Results saved: {save_path}")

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

    phase2_sobol()

    t_total = time.perf_counter() - t_start
    print(f"\n{'#'*70}")
    print(f"  Pipeline complete: {_hms(t_total)} total")
    print(f"{'#'*70}\n")


if __name__ == "__main__":
    main()