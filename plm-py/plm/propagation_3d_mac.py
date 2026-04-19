"""
Module: propagation_3d_mac
Description: M2 Mac-optimised (NumPy/SciPy Accelerate) PE solver with independent
mechanism toggles for full factorial Sobol analysis.

Uses scipy.fft multi-threaded workers backed by Apple Accelerate vDSP.
Not for production precompute — this generates the low-dimensional factorial database.
"""
from __future__ import annotations
import os
import time
import numpy as np
from .types import (
    PE3DConfig, LayerConfig, FloorProperties, SOUND_SPEED_REF,
    CALVING_LAT, CALVING_LON, R_EARTH, GLACIAL_DIAMICTON, LAND_ROCK,
    LITHOLOGY_TABLE, RECEIVER_DEPTH, N_THETA,
)

# ── FFT backend: scipy with Accelerate on macOS ──
try:
    import scipy.fft as _fft
    _FFT_WORKERS = int(os.environ.get("SCIPY_FFT_WORKERS", -1))

    def _fft2(x):
        return _fft.fft2(x, workers=_FFT_WORKERS)

    def _ifft2(x):
        return _fft.ifft2(x, workers=_FFT_WORKERS)

    _FFT_BACKEND = f"scipy/Accelerate (workers={_FFT_WORKERS})"
except ImportError:
    def _fft2(x):
        return np.fft.fft2(x)

    def _ifft2(x):
        return np.fft.ifft2(x)

    _FFT_BACKEND = "numpy (single-threaded fallback)"


class FastConfig:
    """Low-dimensional grid for factorial/Sobol runs on M2.

    - 24 bearings (every 15 deg)
    - Depth steps: min(100m, wavelength/3) — adaptive per frequency
    - Range steps: 2*wavelength (coarser than production)
    - Max depth: 5000m
    """
    n_theta = 24
    c_ref = SOUND_SPEED_REF
    n_pade = 1
    absorb_fraction = 0.1

    @staticmethod
    def grid_params(freq, max_range, max_depth=5000.0):
        wavelength = SOUND_SPEED_REF / freq
        dz = min(100.0, wavelength / 3.0)
        dr = min(max(wavelength * 2, 2.0), 400.0)
        nz = int(np.ceil(max_depth / dz))
        nr = int(np.ceil(max_range / dr))
        nz_pow2 = int(2 ** np.ceil(np.log2(nz)))
        return dr, dz, nr, nz_pow2


def solve_3d_pe(freq: float,
                source_depth: float,
                max_range: float,
                layer: LayerConfig = None,
                gebco: dict = None,
                glorys: dict = None,
                era5: dict = None,
                dutkiewicz: dict = None,
                nsidc: dict = None,
                month: int = 1,
                config=None,
                lat0: float = CALVING_LAT,
                lon0: float = CALVING_LON,
                receiver_depth: float = RECEIVER_DEPTH,
                waveguide_bearings: list = None,
                return_complex: bool = False,
                delta_t: float = 0.0,
                delta_s: float = 0.0,
                c_bottom: float = 0.0,
                use_ssp: bool = None,
                use_bathy: bool = None,
                use_seabed: bool = None,
                use_surface: bool = None,
                ) -> dict:

    t_total_start = time.perf_counter()

    if config is None:
        config = PE3DConfig()

    # ── Resolve mechanism toggles ──
    if any(v is not None for v in [use_ssp, use_bathy, use_seabed, use_surface]):
        _ssp_active = use_ssp if use_ssp is not None else False
        _bathy_active = use_bathy if use_bathy is not None else False
        _seabed_active = use_seabed if use_seabed is not None else False
        _surface_active = use_surface if use_surface is not None else False
    else:
        if layer is None:
            layer = LayerConfig.L4_SURFACE
        _ssp_active = layer.value >= LayerConfig.L1_SSP.value
        _bathy_active = layer.value >= LayerConfig.L2_BATHYMETRY.value
        _seabed_active = layer.value >= LayerConfig.L3_SEABED.value
        _surface_active = layer.value >= LayerConfig.L4_SURFACE.value

    if isinstance(config, FastConfig):
        dr, dz, nr, nz = FastConfig.grid_params(freq, max_range)
    else:
        dr, dz, nr, nz = PE3DConfig.grid_params(freq, max_range)

    ntheta = config.n_theta
    c_ref = config.c_ref
    k0 = 2.0 * np.pi * freq / c_ref

    nz_ext = 2 * nz
    depth_grid = np.arange(nz) * dz

    output_interval = max(1, int(1000.0 / dr))
    nr_out = max(1, nr // output_interval)

    if waveguide_bearings is None:
        waveguide_bearings = [0]

    iz_rx = int(np.clip(receiver_depth / dz, 0, nz - 1))

    print(f"      FFT: {_FFT_BACKEND}")
    print(f"      Grid: dr={dr:.1f}m  dz={dz:.1f}m  nr={nr}  nz={nz}  ntheta={ntheta}")
    print(f"      Range: {nr} steps → {nr_out} output points")
    print(f"      Mechanisms: SSP={'ON' if _ssp_active else 'off'}"
          f"  Bathy={'ON' if _bathy_active else 'off'}"
          f"  Seabed={'ON' if _seabed_active else 'off'}"
          f"  Surface={'ON' if _surface_active else 'off'}")

    # ── Environment build (timed) ──
    t_env_start = time.perf_counter()

    bath_arr, bath_interval = _build_bathymetry_factorial(
        _bathy_active, gebco, lat0, lon0, nr, ntheta, dr)
    ssp_arr, ssp_interval = _build_ssp_field_factorial(
        _ssp_active, glorys, lat0, lon0, nr, ntheta, dr,
        depth_grid, month, delta_t, delta_s)
    floor_props = _get_floor_props_factorial(_bathy_active, dutkiewicz, c_bottom)

    env_interval = min(bath_interval, ssp_interval)
    n_env = max(1, (nr + env_interval - 1) // env_interval)
    n_bath = bath_arr.shape[0]
    n_ssp = ssp_arr.shape[0]

    n_sq_land = 0j
    _hb_denom = 40.0 * np.pi * np.log10(np.e)

    def _floor_to_nsq(fp):
        c_s = fp.speed
        adb = fp.attenuation * c_s / 1000.0
        nsq = (c_ref / c_s) ** 2
        d = adb / _hb_denom
        return nsq * (1.0 + 1j * d) ** 2

    lith_nsq_lut = np.zeros(14, dtype=np.complex128)
    n_sq_default = _floor_to_nsq(floor_props)
    for code in range(14):
        lith_nsq_lut[code] = _floor_to_nsq(
            LITHOLOGY_TABLE.get(code, floor_props))

    sed_arr = None
    sed_interval = nr
    n_sed = 1
    if _bathy_active and _seabed_active and dutkiewicz is not None:
        if "lithology" in dutkiewicz:
            from .data import build_sediment_cylinder
            sed_arr, sed_interval = build_sediment_cylinder(
                dutkiewicz, lat0, lon0, nr, ntheta, dr)
            n_sed = sed_arr.shape[0]

    if _bathy_active:
        c_land = LAND_ROCK.speed
        alpha_land_db_lam = LAND_ROCK.attenuation * c_land / 1000.0
        n_land_sq = (c_ref / c_land) ** 2
        delta_land = alpha_land_db_lam / _hb_denom
        n_sq_land = n_land_sq * (1.0 + 1j * delta_land) ** 2

    t_env_elapsed = time.perf_counter() - t_env_start
    print(f"      Env build: {t_env_elapsed:.2f}s")

    iz_grid = np.arange(nz, dtype=np.int32)[np.newaxis, :]
    theta_idx = np.arange(ntheta, dtype=np.int32)

    def _build_env_slice(env_i):
        bi = min(env_i * env_interval // bath_interval, n_bath - 1) if n_bath > 1 else 0
        si = min(env_i * env_interval // ssp_interval, n_ssp - 1) if n_ssp > 1 else 0
        n_sq = np.empty((ntheta, nz), dtype=np.complex128)
        np.divide(c_ref, ssp_arr[si], out=n_sq.real)
        n_sq.imag[:] = 0.0
        np.square(n_sq, out=n_sq)
        iz_floors = np.clip(
            (bath_arr[bi] / dz).astype(np.int32), 1, nz - 1)
        floor_mask = iz_grid >= iz_floors[:, np.newaxis]
        if _bathy_active:
            if _seabed_active and sed_arr is not None:
                sedi = min(env_i * env_interval // sed_interval, n_sed - 1) if n_sed > 1 else 0
                codes = sed_arr[sedi]
                safe_codes = np.clip(codes, 0, 13)
                per_theta_nsq = lith_nsq_lut[safe_codes]
                n_sq_sed_2d = np.broadcast_to(
                    per_theta_nsq[:, np.newaxis], (ntheta, nz))
                n_sq[floor_mask] = n_sq_sed_2d[floor_mask]
            elif _seabed_active:
                n_sq[floor_mask] = n_sq_default
            else:
                last_water = n_sq[theta_idx, iz_floors - 1]
                n_sq[floor_mask] = np.repeat(last_water, nz - iz_floors)
        else:
            last_water = n_sq[theta_idx, iz_floors - 1]
            n_sq[floor_mask] = np.repeat(last_water, nz - iz_floors)
        if _bathy_active:
            is_land = bath_arr[bi] < 0.5
            if np.any(is_land):
                n_sq[is_land, :] = n_sq_land
        return n_sq

    absorb_depth = int(nz * config.absorb_fraction)
    absorb_profile = np.ones(nz, dtype=np.float64)
    if absorb_depth > 0:
        taper = np.linspace(0, np.pi / 2, absorb_depth)
        absorb_profile[-absorb_depth:] = np.cos(taper) ** 2

    surface_absorb = np.ones((ntheta, nz), dtype=np.float64)
    sigma_arr = None
    ice_arr = None
    ice_interval = nr
    sigma_interval = nr
    surf_interval = nr
    n_surf = 1
    n_surf_cells = 0
    n_sigma = 0
    _R_ICE = 0.0

    if _surface_active:
        from .data import build_surface_cylinder, build_ice_cylinder
        from .physics import R_ICE as _R_ICE_val
        _R_ICE = _R_ICE_val
        sigma_arr, sigma_interval = build_surface_cylinder(
            era5, lat0, lon0, nr, ntheta, dr, month)
        n_sigma = sigma_arr.shape[0]
        if nsidc is not None:
            ice_arr, ice_interval = build_ice_cylinder(
                nsidc, lat0, lon0, nr, ntheta, dr, month)
        surf_interval = sigma_interval
        if ice_arr is not None:
            surf_interval = min(sigma_interval, ice_interval)
        n_surf = max(1, (nr + surf_interval - 1) // surf_interval)
        n_surf_cells = max(2, min(int(np.ceil(5.0 / dz)), nz // 10))

    def _build_surface_absorber(surf_i):
        sa = np.ones((ntheta, nz), dtype=np.float64)
        if not _surface_active:
            return sa
        si = min(surf_i, n_sigma - 1) if n_sigma > 1 else 0
        for it in range(ntheta):
            sig = float(sigma_arr[si, it])
            ra = 2.0 * k0 * sig
            r_eckart = np.exp(-min(ra * ra, 500.0))
            c_ice = 0.0
            if ice_arr is not None:
                n_ice = ice_arr.shape[0]
                ii = min(surf_i * surf_interval // ice_interval, n_ice - 1) if n_ice > 1 else 0
                c_ice = float(ice_arr[ii, it])
            r_eff = c_ice * _R_ICE + (1.0 - c_ice) * r_eckart
            if r_eff < 1.0 - 1e-10:
                alpha_surf = -np.log(max(r_eff, 1e-10)) / (n_surf_cells * dz)
                for iz in range(n_surf_cells):
                    depth_frac = 1.0 - iz / n_surf_cells
                    sa[it, iz] = np.exp(-alpha_surf * depth_frac * dz)
        return sa

    surface_absorb = _build_surface_absorber(0)

    # ── Collins self-starter ──
    z_gauss = depth_grid - source_depth
    starter = np.exp(-k0 * z_gauss ** 2 / 2.0) * (k0 / np.pi) ** 0.25
    starter *= absorb_profile
    starter[0] = 0.0
    starter = starter / (np.sqrt(np.sum(np.abs(starter) ** 2) * dz) + 1e-30)

    # ── Allocate arrays ──
    t_alloc_start = time.perf_counter()

    absorb_2d = absorb_profile[np.newaxis, :]
    surf_absorb_2d = surface_absorb.copy()

    kz_vals = np.fft.fftfreq(nz_ext, d=dz) * 2.0 * np.pi
    kz_ext_sq = (kz_vals ** 2)[np.newaxis, :]

    m_vals = np.fft.fftfreq(ntheta, d=1.0 / ntheta)
    m_sq_2d = (m_vals ** 2)[:, np.newaxis]

    k0_sq = k0 ** 2
    phase_coeff = 1j * k0 * dr * 0.25

    u = np.zeros((ntheta, nz), dtype=np.complex128)
    u[:, :] = starter[np.newaxis, :]

    u_ext = np.zeros((ntheta, nz_ext), dtype=np.complex128)
    flip_idx = np.arange(1, nz, dtype=np.int64)

    planview = np.zeros((nr_out, ntheta), dtype=np.float64)
    wg_data = {wb: np.zeros((nr_out, nz), dtype=np.float64)
               for wb in waveguide_bearings}
    pv_complex = None
    if return_complex:
        pv_complex = np.zeros((nr_out, ntheta), dtype=np.complex128)

    t_alloc_elapsed = time.perf_counter() - t_alloc_start
    print(f"      Alloc: {t_alloc_elapsed:.2f}s")

    cur_env = _build_env_slice(0)
    prev_env_i = 0
    prev_surf_i = 0
    out_idx = 0

    # ── Range-marching loop (timed with milestones) ──
    t_march_start = time.perf_counter()
    t_fft_total = 0.0
    t_phase_total = 0.0
    t_output_total = 0.0
    report_interval = max(1, nr // 10)  # report every 10%

    for ir in range(nr):
        r = max((ir + 1) * dr, dr)
        env_i = min(ir // env_interval, n_env - 1)

        if env_i != prev_env_i:
            cur_env = _build_env_slice(env_i)
            prev_env_i = env_i

        if _surface_active:
            surf_i = min(ir // surf_interval, n_surf - 1)
            if surf_i != prev_surf_i:
                surf_absorb_2d = _build_surface_absorber(surf_i)
                prev_surf_i = surf_i

        # Phase screen
        t_p = time.perf_counter()
        phase_half = np.exp(phase_coeff * (cur_env - 1.0))
        u *= phase_half
        u[:, 0] = 0.0
        t_phase_total += time.perf_counter() - t_p

        # Odd extension
        u_ext[:, :nz] = u
        u_ext[:, nz:] = 0.0
        u_ext[:, nz_ext - flip_idx] = -u[:, flip_idx]

        # FFT + propagator + IFFT
        t_f = time.perf_counter()
        u_hat = _fft2(u_ext)

        m_sq_over_r_sq = m_sq_2d / (r * r)
        arg = k0_sq - kz_ext_sq - m_sq_over_r_sq

        kr = np.sqrt(np.maximum(arg, 0.0) + 0j)
        propagator = np.exp(1j * (kr - k0) * dr)
        evanescent = arg < 0
        propagator[evanescent] = np.exp(
            -np.sqrt(-arg[evanescent]) * dr)

        u_hat *= propagator
        u_ext = _ifft2(u_hat)
        t_fft_total += time.perf_counter() - t_f

        # Second half phase screen + absorbers
        t_p2 = time.perf_counter()
        u[:, :] = u_ext[:, :nz]
        u[:, 0] = 0.0
        u *= phase_half
        u *= absorb_2d
        u *= surf_absorb_2d
        t_phase_total += time.perf_counter() - t_p2

        # Output sampling
        if (ir + 1) % output_interval == 0 and out_idx < nr_out:
            t_o = time.perf_counter()
            sqrt_r = np.sqrt(max((ir + 1) * dr, 1.0))
            pressure = u / sqrt_r
            intensity = np.abs(pressure) ** 2
            safe_i = np.maximum(intensity, 1e-300)
            tl_slice = np.where(
                intensity > 1e-30,
                -10.0 * np.log10(safe_i),
                300.0)

            planview[out_idx, :] = tl_slice[:, iz_rx]

            if return_complex:
                pv_complex[out_idx, :] = pressure[:, iz_rx]

            for wb in waveguide_bearings:
                itheta = int(wb) % ntheta
                wg_data[wb][out_idx, :] = tl_slice[itheta, :]

            out_idx += 1
            t_output_total += time.perf_counter() - t_o

        # Progress milestones
        if (ir + 1) % report_interval == 0:
            pct = 100.0 * (ir + 1) / nr
            range_km = (ir + 1) * dr / 1000.0
            elapsed = time.perf_counter() - t_march_start
            rate = (ir + 1) / elapsed
            eta = (nr - ir - 1) / rate
            print(f"      {pct:5.1f}%  r={range_km:6.1f}km  "
                  f"elapsed={elapsed:6.1f}s  ETA={eta:5.1f}s  "
                  f"[FFT={t_fft_total:.1f}s phase={t_phase_total:.1f}s]",
                  flush=True)

    t_march_elapsed = time.perf_counter() - t_march_start

    del ssp_arr, bath_arr

    ranges_out = np.arange(1, nr_out + 1) * output_interval * dr

    # ── Timing summary ──
    t_total_elapsed = time.perf_counter() - t_total_start
    print(f"      ── Timing breakdown ──")
    print(f"      Env build:     {t_env_elapsed:7.2f}s")
    print(f"      Alloc:         {t_alloc_elapsed:7.2f}s")
    print(f"      March total:   {t_march_elapsed:7.2f}s")
    print(f"        FFT/IFFT:    {t_fft_total:7.2f}s ({100*t_fft_total/max(t_march_elapsed,0.01):.0f}%)")
    print(f"        Phase scr:   {t_phase_total:7.2f}s ({100*t_phase_total/max(t_march_elapsed,0.01):.0f}%)")
    print(f"        Output:      {t_output_total:7.2f}s")
    print(f"      TOTAL:         {t_total_elapsed:7.2f}s")

    result = {
        "planview_tl": planview[:out_idx],
        "waveguides": {wb: wg_data[wb][:out_idx] for wb in waveguide_bearings},
        "ranges": ranges_out[:out_idx],
        "depth_grid": depth_grid,
        "freq": freq,
        "dr": dr,
        "dz": dz,
        "nr": nr,
        "nz": nz,
        "ntheta": ntheta,
        "toggles": {
            "ssp": _ssp_active,
            "bathy": _bathy_active,
            "seabed": _seabed_active,
            "surface": _surface_active,
        },
        "timing": {
            "env_build_s": t_env_elapsed,
            "alloc_s": t_alloc_elapsed,
            "march_s": t_march_elapsed,
            "fft_s": t_fft_total,
            "phase_s": t_phase_total,
            "output_s": t_output_total,
            "total_s": t_total_elapsed,
        },
    }

    if return_complex and pv_complex is not None:
        result["planview_complex"] = pv_complex[:out_idx]

    return result


# ══════════════════════════════════════════════════════════════
# Factorial-aware build functions
# ══════════════════════════════════════════════════════════════

def _build_bathymetry_factorial(bathy_active, gebco, lat0, lon0, nr, ntheta, dr):
    if not bathy_active:
        return np.full((1, ntheta), 300.0, dtype=np.float64), nr
    if gebco is None:
        raise RuntimeError("Bathymetry toggle is ON but no GEBCO data was loaded")
    from .data import build_bathymetry_cylinder
    return build_bathymetry_cylinder(gebco, lat0, lon0, nr, ntheta, dr)


def _build_ssp_field_factorial(ssp_active, glorys, lat0, lon0, nr, ntheta, dr,
                               depth_grid, month, delta_t, delta_s):
    nz = len(depth_grid)
    if not ssp_active:
        return np.full((1, ntheta, nz), SOUND_SPEED_REF, dtype=np.float64), nr
    if glorys is None:
        raise RuntimeError("SSP toggle is ON but no GLORYS data was loaded")
    from .data import build_ssp_cylinder
    c_field, ssp_interval = build_ssp_cylinder(
        glorys, lat0, lon0, nr, ntheta, dr, depth_grid, month)
    if abs(delta_t) > 1e-6 or abs(delta_s) > 1e-6:
        from .physics import mackenzie_speed
        dc = (mackenzie_speed(2.0 + delta_t, 34.7 + delta_s, 100.0)
              - mackenzie_speed(2.0, 34.7, 100.0))
        c_field += dc
    return c_field, ssp_interval


def _get_floor_props_factorial(bathy_active, dutkiewicz, c_bottom):
    if not bathy_active:
        return FloorProperties(speed=1e6, density=1e6, attenuation=0.0)
    props = GLACIAL_DIAMICTON
    if c_bottom > 0:
        props = FloorProperties(
            speed=c_bottom, density=props.density,
            attenuation=props.attenuation)
    return props
