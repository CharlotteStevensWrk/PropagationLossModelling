"""
Module: propagation_3d
Description: Three-dimensional cylindrical parabolic equation solver via CuPy/cuFFT, implementing Lin et al. (2013) split-step Fourier with Feit-Fleck (1978) phase screen and Collins (1993) self-starter.
"""
from __future__ import annotations
import numpy as np
from .types import (
    PE3DConfig, LayerConfig, FloorProperties, SOUND_SPEED_REF,
    CALVING_LAT, CALVING_LON, R_EARTH, GLACIAL_DIAMICTON, LAND_ROCK,
    LITHOLOGY_TABLE, RECEIVER_DEPTH, N_THETA,
)


def _ensure_cupy():
    import cupy as cp
    return cp


def solve_3d_pe(freq: float,
                source_depth: float,
                max_range: float,
                layer: LayerConfig,
                gebco: dict = None,
                glorys: dict = None,
                era5: dict = None,
                dutkiewicz: dict = None,
                nsidc: dict = None,
                month: int = 1,
                config: PE3DConfig = None,
                lat0: float = CALVING_LAT,
                lon0: float = CALVING_LON,
                receiver_depth: float = RECEIVER_DEPTH,
                waveguide_bearings: list = None,
                return_complex: bool = False,
                delta_t: float = 0.0,
                delta_s: float = 0.0,
                c_bottom: float = 0.0,
                seabed_scale: float = 1.0,
                wind_scale: float = 1.0,
                ice_bias: float = 0.0,
                ) -> dict:
    cp = _ensure_cupy()

    if config is None:
        config = PE3DConfig()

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

    bath_arr, bath_interval = _build_bathymetry(
        layer, gebco, lat0, lon0, nr, ntheta, dr)
    ssp_arr, ssp_interval = _build_ssp_field(
        layer, glorys, lat0, lon0, nr, ntheta, dr,
        depth_grid, month, delta_t, delta_s)
    floor_props = _get_floor_props(layer, dutkiewicz, c_bottom)

    env_interval = min(bath_interval, ssp_interval)
    n_env = max(1, (nr + env_interval - 1) // env_interval)
    n_bath = bath_arr.shape[0]
    n_ssp = ssp_arr.shape[0]

    seabed_active = layer.value >= LayerConfig.L2_BATHYMETRY.value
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
        base = LITHOLOGY_TABLE.get(code, floor_props)
        scaled = FloorProperties(
            speed=base.speed * seabed_scale,
            density=base.density,
            attenuation=base.attenuation)
        lith_nsq_lut[code] = _floor_to_nsq(scaled)

    sed_arr = None
    sed_interval = nr
    n_sed = 1
    if seabed_active and layer.value >= LayerConfig.L3_SEABED.value and dutkiewicz is not None:
        if "lithology" in dutkiewicz:
            from .data import build_sediment_cylinder
            sed_arr, sed_interval = build_sediment_cylinder(
                dutkiewicz, lat0, lon0, nr, ntheta, dr)
            n_sed = sed_arr.shape[0]

    if seabed_active:
        c_land = LAND_ROCK.speed
        alpha_land_db_lam = LAND_ROCK.attenuation * c_land / 1000.0
        n_land_sq = (c_ref / c_land) ** 2
        delta_land = alpha_land_db_lam / _hb_denom
        n_sq_land = n_land_sq * (1.0 + 1j * delta_land) ** 2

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
        if seabed_active:
            if sed_arr is not None:
                sedi = min(env_i * env_interval // sed_interval, n_sed - 1) if n_sed > 1 else 0
                codes = sed_arr[sedi]
                safe_codes = np.clip(codes, 0, 13)
                per_theta_nsq = lith_nsq_lut[safe_codes]
                n_sq_sed_2d = np.broadcast_to(
                    per_theta_nsq[:, np.newaxis], (ntheta, nz))
                n_sq[floor_mask] = n_sq_sed_2d[floor_mask]
            else:
                n_sq[floor_mask] = n_sq_default
        else:
            last_water = n_sq[theta_idx, iz_floors - 1]
            n_sq[floor_mask] = np.repeat(last_water, nz - iz_floors)
        if seabed_active:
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
    _l4_active = layer.value >= LayerConfig.L4_SURFACE.value
    sigma_arr = None
    ice_arr = None
    ice_interval = nr
    sigma_interval = nr
    surf_interval = nr
    n_surf = 1
    n_surf_cells = 0
    n_sigma = 0
    _R_ICE = 0.0

    if _l4_active:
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
        if not _l4_active:
            return sa
        si = min(surf_i, n_sigma - 1) if n_sigma > 1 else 0
        for it in range(ntheta):
            sig = float(sigma_arr[si, it]) * wind_scale
            ra = 2.0 * k0 * sig
            r_eckart = np.exp(-min(ra * ra, 500.0))
            c_ice = 0.0
            if ice_arr is not None:
                n_ice = ice_arr.shape[0]
                ii = min(surf_i * surf_interval // ice_interval, n_ice - 1) if n_ice > 1 else 0
                c_ice = float(np.clip(ice_arr[ii, it] + ice_bias, 0.0, 1.0))
            r_eff = c_ice * _R_ICE + (1.0 - c_ice) * r_eckart
            if r_eff < 1.0 - 1e-10:
                alpha_surf = -np.log(max(r_eff, 1e-10)) / (n_surf_cells * dz)
                for iz in range(n_surf_cells):
                    depth_frac = 1.0 - iz / n_surf_cells
                    sa[it, iz] = np.exp(-alpha_surf * depth_frac * dz)
        return sa

    surface_absorb = _build_surface_absorber(0)

    z_gauss = depth_grid - source_depth
    starter = np.exp(-k0 * z_gauss ** 2 / 2.0) * (k0 / np.pi) ** 0.25
    starter *= absorb_profile
    starter[0] = 0.0
    starter = starter / (np.sqrt(np.sum(np.abs(starter) ** 2) * dz) + 1e-30)

    absorb_2d = cp.asarray(absorb_profile)[cp.newaxis, :]
    surf_absorb_2d = cp.asarray(surface_absorb)

    kz_vals = np.fft.fftfreq(nz_ext, d=dz) * 2.0 * np.pi
    kz_ext_sq = cp.asarray(kz_vals ** 2)[cp.newaxis, :]

    m_vals = np.fft.fftfreq(ntheta, d=1.0 / ntheta)
    m_sq_2d = cp.asarray(m_vals ** 2)[:, cp.newaxis]

    k0_sq = k0 ** 2
    phase_coeff = 1j * k0 * dr * 0.25

    u = cp.zeros((ntheta, nz), dtype=cp.complex128)
    starter_gpu = cp.asarray(starter.astype(np.complex128))
    u[:, :] = starter_gpu[cp.newaxis, :]

    u_ext = cp.zeros((ntheta, nz_ext), dtype=cp.complex128)
    flip_idx = cp.arange(1, nz, dtype=cp.int64)

    planview_gpu = cp.zeros((nr_out, ntheta), dtype=cp.float64)
    wg_gpu = {wb: cp.zeros((nr_out, nz), dtype=cp.float64)
              for wb in waveguide_bearings}
    pv_complex_gpu = None
    if return_complex:
        pv_complex_gpu = cp.zeros((nr_out, ntheta), dtype=cp.complex128)

    cur_env_gpu = cp.asarray(_build_env_slice(0))
    prev_env_i = 0
    prev_surf_i = 0
    out_idx = 0

    for ir in range(nr):
        r = max((ir + 1) * dr, dr)
        env_i = min(ir // env_interval, n_env - 1)

        if env_i != prev_env_i:
            cur_env_gpu = cp.asarray(_build_env_slice(env_i))
            prev_env_i = env_i

        if _l4_active:
            surf_i = min(ir // surf_interval, n_surf - 1)
            if surf_i != prev_surf_i:
                surf_absorb_2d = cp.asarray(_build_surface_absorber(surf_i))
                prev_surf_i = surf_i

        phase_half = cp.exp(phase_coeff * (cur_env_gpu - 1.0))
        u *= phase_half
        u[:, 0] = 0.0

        u_ext[:, :nz] = u
        u_ext[:, nz:] = 0.0
        u_ext[:, nz_ext - flip_idx] = -u[:, flip_idx]

        u_hat = cp.fft.fft2(u_ext)

        m_sq_over_r_sq = m_sq_2d / (r * r)
        arg = k0_sq - kz_ext_sq - m_sq_over_r_sq

        kr = cp.sqrt(cp.maximum(arg, 0.0) + 0j)
        propagator = cp.exp(1j * (kr - k0) * dr)
        evanescent = arg < 0
        propagator[evanescent] = cp.exp(
            -cp.sqrt(-arg[evanescent]) * dr)

        u_hat *= propagator
        u_ext = cp.fft.ifft2(u_hat)

        u[:, :] = u_ext[:, :nz]
        u[:, 0] = 0.0
        u *= phase_half
        u *= absorb_2d
        u *= surf_absorb_2d

        if (ir + 1) % output_interval == 0 and out_idx < nr_out:
            sqrt_r = np.sqrt(max((ir + 1) * dr, 1.0))
            pressure = u / sqrt_r
            intensity = cp.abs(pressure) ** 2
            safe_i = cp.maximum(intensity, 1e-300)
            tl_slice = cp.where(
                intensity > 1e-30,
                -10.0 * cp.log10(safe_i),
                300.0)

            planview_gpu[out_idx, :] = tl_slice[:, iz_rx]

            if return_complex:
                pv_complex_gpu[out_idx, :] = pressure[:, iz_rx]

            for wb in waveguide_bearings:
                itheta = int(wb) % ntheta
                wg_gpu[wb][out_idx, :] = tl_slice[itheta, :]

            out_idx += 1

    del ssp_arr, bath_arr, cur_env_gpu

    ranges_out = np.arange(1, nr_out + 1) * output_interval * dr

    result = {
        "planview_tl": cp.asnumpy(planview_gpu[:out_idx]),
        "waveguides": {wb: cp.asnumpy(wg_gpu[wb][:out_idx])
                       for wb in waveguide_bearings},
        "ranges": ranges_out[:out_idx],
        "depth_grid": depth_grid,
        "freq": freq,
        "dr": dr,
        "dz": dz,
        "nr": nr,
        "nz": nz,
        "ntheta": ntheta,
    }

    if return_complex and pv_complex_gpu is not None:
        result["planview_complex"] = cp.asnumpy(pv_complex_gpu[:out_idx])

    return result


def _build_bathymetry(layer, gebco, lat0, lon0, nr, ntheta, dr):
    if layer.value < LayerConfig.L2_BATHYMETRY.value:
        return np.full((1, ntheta), 300.0, dtype=np.float64), nr

    if gebco is None:
        raise RuntimeError(
            f"Layer {layer.name} requires GEBCO bathymetry but none was loaded")

    from .data import build_bathymetry_cylinder
    return build_bathymetry_cylinder(gebco, lat0, lon0, nr, ntheta, dr)


def _build_ssp_field(layer, glorys, lat0, lon0, nr, ntheta, dr,
                     depth_grid, month, delta_t, delta_s):
    nz = len(depth_grid)
    if layer.value < LayerConfig.L1_SSP.value:
        return np.full((1, ntheta, nz), SOUND_SPEED_REF, dtype=np.float64), nr

    if glorys is None:
        raise RuntimeError(
            f"Layer {layer.name} requires GLORYS data but none was loaded")

    from .data import build_ssp_cylinder
    c_field, ssp_interval = build_ssp_cylinder(
        glorys, lat0, lon0, nr, ntheta, dr, depth_grid, month)

    if abs(delta_t) > 1e-6 or abs(delta_s) > 1e-6:
        from .physics import mackenzie_speed
        dc = (mackenzie_speed(2.0 + delta_t, 34.7 + delta_s, 100.0)
              - mackenzie_speed(2.0, 34.7, 100.0))
        c_field += dc

    return c_field, ssp_interval


def _get_floor_props(layer, dutkiewicz, c_bottom):
    if layer.value < LayerConfig.L2_BATHYMETRY.value:
        return FloorProperties(speed=1e6, density=1e6, attenuation=0.0)

    props = GLACIAL_DIAMICTON
    if c_bottom > 0:
        props = FloorProperties(
            speed=c_bottom, density=props.density,
            attenuation=props.attenuation)
    return props


