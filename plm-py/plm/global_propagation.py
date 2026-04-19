"""
Module: global_propagation
Description: Global-scale transmission loss extrapolation via bathymetric great-circle marching from precomputed PE boundary values.
"""
from __future__ import annotations
import numpy as np
from .types import (
    R_EARTH, SOUND_SPEED_REF, N_THETA,
    GLOBAL_MODE_STRIP_DB_PER_KM, GLOBAL_LAND_TL,
)
from .physics import ainslie_absorption
from .data import bilinear_2d_vec


def extract_global_transects(gebco_global: dict, lat0: float, lon0: float,
                             max_range: float, step: float) -> tuple:
    n_steps = int(np.ceil(max_range / step))
    ranges = (np.arange(n_steps, dtype=np.float64) + 1) * step
    ntheta = N_THETA
    bearings_rad = np.radians(np.arange(ntheta, dtype=np.float64))

    glat = gebco_global["lat"]
    glon = gebco_global["lon"]
    elev = gebco_global["elevation"]

    lat0_r = np.radians(lat0)
    cos_lat0 = np.cos(lat0_r)
    sin_lat0 = np.sin(lat0_r)
    cos_b = np.cos(bearings_rad)
    sin_b = np.sin(bearings_rad)

    depths = np.zeros((n_steps, ntheta), dtype=np.float32)

    for ir in range(n_steps):
        delta = ranges[ir] / R_EARTH
        cos_d = np.cos(delta)
        sin_d = np.sin(delta)

        t_lats = np.degrees(
            np.arcsin(sin_lat0 * cos_d + cos_lat0 * sin_d * cos_b))
        t_lons = lon0 + np.degrees(
            np.arctan2(sin_b * sin_d * cos_lat0,
                       cos_d - sin_lat0 * np.sin(np.radians(t_lats))))

        elev_vals = bilinear_2d_vec(glat, glon, elev, t_lats, t_lons)
        depths[ir, :] = np.maximum(0.0, -elev_vals)

    return ranges, depths


def march_global(boundary_tl: np.ndarray, boundary_range: float,
                 freq: float, global_ranges: np.ndarray,
                 global_depths: np.ndarray) -> np.ndarray:
    ntheta = boundary_tl.shape[0]
    n_steps = len(global_ranges)

    alpha_per_m = ainslie_absorption(freq) / 1000.0
    wavelength = SOUND_SPEED_REF / max(freq, 0.01)
    min_depth = wavelength * 0.5

    tl = np.full((n_steps, ntheta), GLOBAL_LAND_TL, dtype=np.float32)
    dead = boundary_tl > 250.0
    extra_loss = np.zeros(ntheta, dtype=np.float64)

    for ir in range(n_steps):
        r = global_ranges[ir]
        r_prev = global_ranges[ir - 1] if ir > 0 else boundary_range
        dr_km = (r - r_prev) / 1000.0

        spreading = 10.0 * np.log10(r / boundary_range)
        absorption = alpha_per_m * (r - boundary_range)

        d = global_depths[ir, :]

        newly_dead = (~dead) & (d < 1.0)
        dead |= newly_dead

        shallow = (~dead) & (d < min_depth)
        shortfall = np.where(shallow, (min_depth - d) / min_depth, 0.0)
        extra_loss += GLOBAL_MODE_STRIP_DB_PER_KM * shortfall * dr_km

        active = ~dead
        vals = boundary_tl[active] + spreading + absorption + extra_loss[active]
        tl[ir, active] = np.minimum(vals, GLOBAL_LAND_TL).astype(np.float32)

    return tl
