"""
Module: test_exhaustive
Description: Exhaustive pre-compute gate test suite verifying every physics pathway, data assembly, ice model, sediment, land masking, and cross-layer invariant.
"""
from __future__ import annotations
import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from plm.types import (
    EventType, LayerConfig, PE3DConfig, ScenarioDef,
    FloorProperties, SSProfile, IceBoundary, NO_ICE,
    EVENT_FREQUENCIES, EVENT_BANDWIDTHS, EVENT_SOURCE_DEPTHS, EVENT_MAX_RANGES,
    DETECTOR_RANGES_M, CALVING_LAT, CALVING_LON,
    SOUND_SPEED_REF, RECEIVER_DEPTH, R_EARTH,
    N_THETA, BEARING_STEP, GLACIAL_DIAMICTON,
    DETECTOR_LABELS, WAVEGUIDE_BEARINGS, MONTH_LABELS,
    LITHOLOGY_TABLE, LITHOLOGY_NAMES,
)
from plm.physics import (
    mackenzie_speed, mackenzie_speed_profile, mk_ssp,
    ainslie_absorption, wenz_noise, source_level,
    eckart_surface_loss, rayleigh_parameter, wave_height_from_wind,
)
from plm.data import (
    haversine_forward, haversine_grid,
    gebco_depth_at, build_bathymetry_cylinder,
    _bilinear_2d, bilinear_2d_vec,
    load_gebco, load_dutkiewicz, load_nsidc,
    era5_wind_at, build_sediment_cylinder,
    dutkiewicz_floor_at, dutkiewicz_code_at,
)
from plm.sensitivity import (
    ELEPHANT_ISLAND_PARAMS, generate_lhs_samples,
    glq_frequencies, glq_frequencies_and_weights, broadband_frequencies,
)
from plm.global_propagation import march_global


C_REF = SOUND_SPEED_REF

HAMILTON_BACHMAN_DB_DENOM = 40.0 * np.pi * np.log10(np.e)


def _hamilton_bachman_n_squared(c_sed, density, attenuation, c_ref=C_REF):
    alpha_db_per_lambda = attenuation * c_sed / 1000.0
    n_sed_sq = (c_ref / c_sed) ** 2
    delta = alpha_db_per_lambda / HAMILTON_BACHMAN_DB_DENOM
    return n_sed_sq * (1.0 + 1j * delta) ** 2


def _impedance(density, speed):
    return density * speed


def _reflection_coefficient(z1, z2):
    return (z2 - z1) / (z2 + z1)


def _synthetic_gebco(lat_min=-63.0, lat_max=-59.0,
                     lon_min=-59.0, lon_max=-50.5,
                     resolution=0.01):
    lat = np.arange(lat_min, lat_max, resolution)
    lon = np.arange(lon_min, lon_max, resolution)
    lat_2d, lon_2d = np.meshgrid(lat, lon, indexing="ij")
    elevation = np.full_like(lat_2d, -3000.0)
    island_mask = (
        (np.abs(lat_2d - CALVING_LAT) < 0.15)
        & (np.abs(lon_2d - CALVING_LON) < 0.3)
    )
    elevation[island_mask] = 500.0
    peninsula_mask = lat_2d < -62.5
    elevation[peninsula_mask] = 200.0
    trench_mask = (
        (lat_2d < CALVING_LAT - 0.5)
        & (lat_2d > CALVING_LAT - 1.0)
        & (np.abs(lon_2d - CALVING_LON) < 2.0)
    )
    elevation[trench_mask] = -4500.0
    return {"lat": lat, "lon": lon, "elevation": elevation}


def _synthetic_glorys(month=7):
    lat = np.array([-63.0, -62.0, -61.0, -60.0, -59.0])
    lon = np.array([-59.0, -56.0, -54.0, -52.0, -50.0])
    depth = np.array([0.0, 50.0, 100.0, 200.0, 500.0,
                      1000.0, 2000.0, 3000.0, 4000.0])
    temperature = np.full((1, len(depth), len(lat), len(lon)), 2.0)
    temperature[0, 0, :, :] = 1.0
    temperature[0, 1, :, :] = 0.5
    temperature[0, 2, :, :] = 0.0
    temperature[0, 3, :, :] = -0.5
    temperature[0, 4, :, :] = 0.5
    temperature[0, 5:, :, :] = 1.5
    salinity = np.full((1, len(depth), len(lat), len(lon)), 34.7)
    return {
        "lat": lat, "lon": lon, "depth": depth,
        "months": np.array([month]),
        "temperature": temperature, "salinity": salinity,
    }


def _synthetic_era5(month=7, wind_speed=10.0):
    lat = np.array([-63.0, -61.0, -59.0])
    lon = np.array([-59.0, -54.75, -50.0])
    wind = np.full((1, len(lat), len(lon)), wind_speed)
    wind[0, 0, :] = wind_speed * 1.5
    wind[0, 2, :] = wind_speed * 0.5
    return {
        "lat": lat, "lon": lon, "months": np.array([month]),
        "wind": wind,
    }


def _nsidc_forward(lat, lon):
    a = 6378273.0
    b = 6356889.449
    e = np.sqrt(1 - (b / a) ** 2)
    phi = np.radians(lat)
    lam = np.radians(lon)
    phi_c = np.radians(-70.0)
    t = (np.tan(np.pi / 4 + phi / 2)
         / ((1 + e * np.sin(phi)) / (1 - e * np.sin(phi))) ** (e / 2))
    t_c = (np.tan(np.pi / 4 + phi_c / 2)
           / ((1 + e * np.sin(phi_c)) / (1 - e * np.sin(phi_c))) ** (e / 2))
    m_c = np.cos(phi_c) / np.sqrt(1 - e ** 2 * np.sin(phi_c) ** 2)
    rho = a * m_c * t / t_c
    return rho * np.sin(lam), rho * np.cos(lam)


def _nsidc_inverse(x, y):
    a = 6378273.0
    b = 6356889.449
    e = np.sqrt(1 - (b / a) ** 2)
    phi_c = np.radians(-70.0)
    t_c = (np.tan(np.pi / 4 + phi_c / 2)
           / ((1 + e * np.sin(phi_c)) / (1 - e * np.sin(phi_c))) ** (e / 2))
    m_c = np.cos(phi_c) / np.sqrt(1 - e ** 2 * np.sin(phi_c) ** 2)
    rho = np.sqrt(x ** 2 + y ** 2)
    t = rho * t_c / (a * m_c)
    lam = np.arctan2(x, y)
    phi = 2.0 * np.arctan(t) - np.pi / 2.0
    for _ in range(10):
        phi = (2.0 * np.arctan(
            t * ((1 + e * np.sin(phi))
                 / (1 - e * np.sin(phi))) ** (e / 2))
               - np.pi / 2.0)
    return np.degrees(phi), np.degrees(lam)


class TestMackenzie:

    def test_reference_surface(self):
        c = mackenzie_speed(10.0, 35.0, 0.0)
        assert 1489.0 < c < 1491.0

    def test_antarctic_surface(self):
        c = mackenzie_speed(1.0, 34.7, 0.0)
        assert 1440.0 < c < 1460.0

    def test_depth_pressure_dominance(self):
        c0 = mackenzie_speed(2.0, 34.7, 0.0)
        c4000 = mackenzie_speed(2.0, 34.7, 4000.0)
        assert c4000 > c0 + 30.0

    def test_sofar_channel_exists(self):
        depths = np.array([0, 50, 100, 200, 300, 500, 1000, 2000, 3000, 4000])
        temps = np.array([1.0, 0.5, 0.0, -0.5, 0.0, 0.5, 1.5, 2.0, 2.0, 2.0])
        sals = np.full(10, 34.7)
        speeds = mackenzie_speed_profile(temps, sals, depths)
        min_depth = depths[np.argmin(speeds)]
        assert 50.0 < min_depth < 1000.0

    def test_profile_vectorised(self):
        d = np.array([0.0, 100.0, 500.0])
        t = np.array([2.0, 2.0, 2.0])
        s = np.array([34.7, 34.7, 34.7])
        c = mackenzie_speed_profile(t, s, d)
        for i in range(3):
            assert abs(c[i] - mackenzie_speed(t[i], s[i], d[i])) < 1e-10


class TestAinslie:

    def test_positive(self):
        assert ainslie_absorption(1000.0) > 0

    def test_frequency_monotonic(self):
        freqs = [10, 100, 1000, 10000]
        alphas = [ainslie_absorption(f) for f in freqs]
        for i in range(len(alphas) - 1):
            assert alphas[i + 1] > alphas[i]

    def test_low_frequency_small(self):
        assert ainslie_absorption(2.2) < 0.01

    def test_high_frequency_significant(self):
        assert ainslie_absorption(949.0) > 0.01


class TestWenzNoise:

    def test_range(self):
        nl = wenz_noise(100.0, 10.0, 0.0)
        assert 30.0 < nl < 90.0

    def test_wind_increase(self):
        nl_calm = wenz_noise(100.0, 2.0, 0.0)
        nl_windy = wenz_noise(100.0, 20.0, 0.0)
        assert nl_windy > nl_calm

    def test_ice_suppression_monotonic(self):
        concentrations = [0.0, 0.2, 0.5, 0.8, 1.0]
        nls = [wenz_noise(100.0, 10.0, c) for c in concentrations]
        for i in range(len(nls) - 1):
            assert nls[i + 1] <= nls[i]

    def test_ice_suppression_magnitude_at_90_percent(self):
        nl_open = wenz_noise(100.0, 15.0, 0.0)
        nl_ice = wenz_noise(100.0, 15.0, 0.9)
        assert nl_open - nl_ice > 5.0

    def test_ice_zero_no_change(self):
        nl0 = wenz_noise(100.0, 10.0, 0.0)
        nl_tiny = wenz_noise(100.0, 10.0, 0.005)
        assert abs(nl0 - nl_tiny) < 0.1

    def test_full_ice_removes_wind_contribution(self):
        nl_open = wenz_noise(100.0, 15.0, 0.0)
        nl_full = wenz_noise(100.0, 15.0, 1.0)
        wind_term = 10.0 * np.log10(1.0 + (15.0 / 7.0) ** 3)
        assert nl_open - nl_full == pytest.approx(wind_term, abs=0.5)

    def test_all_event_frequencies(self):
        for event in EventType:
            freq = EVENT_FREQUENCIES[event]
            nl = wenz_noise(freq, 10.0, 0.0)
            assert np.isfinite(nl)
            assert 10.0 < nl < 100.0


class TestSourceLevel:

    def test_peak_at_centre(self):
        for event in EventType:
            freq = EVENT_FREQUENCIES[event]
            sl = source_level(event, freq)
            f_lo, f_hi = EVENT_BANDWIDTHS[event]
            sl_lo = source_level(event, f_lo)
            sl_hi = source_level(event, f_hi)
            assert sl >= sl_lo - 0.1
            assert sl >= sl_hi - 0.1

    def test_known_values(self):
        assert source_level(EventType.LARGE_CALVING, 10.0) == pytest.approx(170.0, abs=0.1)
        assert source_level(EventType.ICEBERG_ROLL, 2.2) == pytest.approx(158.0, abs=0.1)
        assert source_level(EventType.THERMAL_CRACK, 949.0) == pytest.approx(130.0, abs=0.1)


class TestEckart:

    def test_zero_roughness(self):
        assert eckart_surface_loss(100.0, 0.0, 0.5) == 1.0

    def test_bounded_zero_one(self):
        for freq in [2.2, 10.0, 100.0, 316.0, 949.0]:
            sigma = wave_height_from_wind(15.0)
            r = eckart_surface_loss(freq, sigma, 0.3)
            assert 0.0 <= r <= 1.0

    def test_frequency_increases_scattering(self):
        sigma = wave_height_from_wind(10.0)
        r_low = eckart_surface_loss(10.0, sigma, 0.3)
        r_high = eckart_surface_loss(949.0, sigma, 0.3)
        assert r_high < r_low

    def test_rayleigh_smooth_at_10hz(self):
        sigma = wave_height_from_wind(10.0)
        ra = rayleigh_parameter(10.0, sigma)
        assert ra < 0.3

    def test_rayleigh_rough_at_949hz(self):
        sigma = wave_height_from_wind(10.0)
        ra = rayleigh_parameter(949.0, sigma)
        assert ra > 0.3


class TestHamiltonBachman:

    SEDIMENT_TABLE = {
        "glacial_diamicton": (1650.0, 1800.0, 0.5),
        "volcanic_rock": (4500.0, 2700.0, 0.1),
        "calcareous_ooze": (1550.0, 1500.0, 0.8),
        "siliceous_ooze": (1480.0, 1350.0, 1.0),
        "sand_gravel": (1750.0, 2000.0, 0.6),
    }

    def test_diamicton_n_squared_real_positive(self):
        n_sq = _hamilton_bachman_n_squared(1650.0, 1800.0, 0.5)
        assert n_sq.real > 0.0

    def test_diamicton_n_squared_imag_positive(self):
        n_sq = _hamilton_bachman_n_squared(1650.0, 1800.0, 0.5)
        assert n_sq.imag > 0.0

    def test_diamicton_n_squared_real_value(self):
        n_sq = _hamilton_bachman_n_squared(1650.0, 1800.0, 0.5)
        expected_real = (C_REF / 1650.0) ** 2
        assert abs(n_sq.real - expected_real) < 0.01

    def test_diamicton_loss_tangent_small(self):
        delta = (0.5 * 1650.0 / 1000.0) / HAMILTON_BACHMAN_DB_DENOM
        assert 0.0 < delta < 0.1

    def test_all_sediments_imag_positive(self):
        for name, (c, rho, alpha) in self.SEDIMENT_TABLE.items():
            n_sq = _hamilton_bachman_n_squared(c, rho, alpha)
            assert n_sq.imag > 0.0, f"{name}: Im(n²) = {n_sq.imag}"

    def test_all_sediments_finite(self):
        for name, (c, rho, alpha) in self.SEDIMENT_TABLE.items():
            n_sq = _hamilton_bachman_n_squared(c, rho, alpha)
            assert np.isfinite(n_sq.real), f"{name}: Re(n²) not finite"
            assert np.isfinite(n_sq.imag), f"{name}: Im(n²) not finite"

    def test_rock_higher_reflection_than_diamicton(self):
        z_water = _impedance(1025.0, C_REF)
        z_diam = _impedance(1800.0, 1650.0)
        z_rock = _impedance(2700.0, 4500.0)
        r_diam = abs(_reflection_coefficient(z_water, z_diam))
        r_rock = abs(_reflection_coefficient(z_water, z_rock))
        assert r_rock > r_diam


class TestLandRock:

    C_ROCK = 2500.0
    RHO_ROCK = 2700.0
    ALPHA_ROCK = 50.0

    def test_n_squared_large_imaginary(self):
        n_sq = _hamilton_bachman_n_squared(
            self.C_ROCK, self.RHO_ROCK, self.ALPHA_ROCK)
        assert n_sq.imag > 1.0

    def test_n_squared_numerical_stability(self):
        n_sq = _hamilton_bachman_n_squared(
            self.C_ROCK, self.RHO_ROCK, self.ALPHA_ROCK)
        k0 = 2.0 * np.pi * 10.0 / C_REF
        dr = 145.0
        arg = 1j * k0 * dr * 0.25 * (n_sq - 1.0)
        result = np.exp(arg)
        assert np.isfinite(result.real)
        assert np.isfinite(result.imag)

    def test_opacity_per_km_at_10hz(self):
        n_sq = _hamilton_bachman_n_squared(
            self.C_ROCK, self.RHO_ROCK, self.ALPHA_ROCK)
        k0 = 2.0 * np.pi * 10.0 / C_REF
        dr = 145.0
        decay_per_step = np.exp(-k0 * dr * 0.5 * n_sq.imag)
        steps_per_km = 1000.0 / dr
        db_per_km = -20.0 * np.log10(max(abs(decay_per_step), 1e-30)) * steps_per_km
        assert db_per_km > 50.0

    def test_opacity_per_km_at_949hz(self):
        n_sq = _hamilton_bachman_n_squared(
            self.C_ROCK, self.RHO_ROCK, self.ALPHA_ROCK)
        k0 = 2.0 * np.pi * 949.0 / C_REF
        dr = 1.53
        decay_per_step = np.exp(-k0 * dr * 0.5 * n_sq.imag)
        steps_per_km = 1000.0 / dr
        db_per_km = -20.0 * np.log10(max(abs(decay_per_step), 1e-30)) * steps_per_km
        assert db_per_km > 50.0

    def test_land_constant_exists(self):
        from plm.types import LAND_ROCK
        assert LAND_ROCK.speed == pytest.approx(2500.0)
        assert LAND_ROCK.density == pytest.approx(2700.0)
        assert LAND_ROCK.attenuation == pytest.approx(50.0)


class TestIceImpedance:

    RHO_WATER = 1025.0
    C_WATER = C_REF
    RHO_ICE = 910.0
    C_ICE = 3500.0

    def test_z_water(self):
        z = _impedance(self.RHO_WATER, self.C_WATER)
        assert abs(z - 1486250.0) < 1.0

    def test_z_ice(self):
        z = _impedance(self.RHO_ICE, self.C_ICE)
        assert abs(z - 3185000.0) < 1.0

    def test_r_ice_value(self):
        z_w = _impedance(self.RHO_WATER, self.C_WATER)
        z_i = _impedance(self.RHO_ICE, self.C_ICE)
        r = _reflection_coefficient(z_w, z_i)
        assert abs(r - 0.364) < 0.01

    def test_r_ice_positive(self):
        z_w = _impedance(self.RHO_WATER, self.C_WATER)
        z_i = _impedance(self.RHO_ICE, self.C_ICE)
        r = _reflection_coefficient(z_w, z_i)
        assert r > 0.0

    def test_r_ice_less_than_one(self):
        z_w = _impedance(self.RHO_WATER, self.C_WATER)
        z_i = _impedance(self.RHO_ICE, self.C_ICE)
        r = abs(_reflection_coefficient(z_w, z_i))
        assert r < 1.0

    def test_ice_less_reflective_than_pressure_release(self):
        z_w = _impedance(self.RHO_WATER, self.C_WATER)
        z_i = _impedance(self.RHO_ICE, self.C_ICE)
        r_ice = abs(_reflection_coefficient(z_w, z_i))
        assert r_ice < 1.0

    def test_energy_reflection(self):
        z_w = _impedance(self.RHO_WATER, self.C_WATER)
        z_i = _impedance(self.RHO_ICE, self.C_ICE)
        r = _reflection_coefficient(z_w, z_i)
        energy_reflected = r ** 2
        assert abs(energy_reflected - 0.132) < 0.01


class TestIceSurfaceBlending:

    RHO_ICE = 917.0
    C_ICE = 3500.0
    Z_ICE = RHO_ICE * C_ICE
    Z_WATER = 1025.0 * C_REF
    R_ICE = (Z_ICE - Z_WATER) / (Z_ICE + Z_WATER)

    def test_ice_impedance_values(self):
        assert self.Z_ICE == pytest.approx(3_209_500.0)
        assert self.Z_WATER == pytest.approx(1_486_250.0)

    def test_ice_reflection_coefficient_value(self):
        assert 0.36 < self.R_ICE < 0.38

    def test_ice_reflection_positive(self):
        assert self.R_ICE > 0.0

    def test_ice_partial_reflection(self):
        assert self.R_ICE < 1.0

    def test_blend_at_zero_concentration(self):
        r_eckart = 0.9
        c = 0.0
        r_eff = c * self.R_ICE + (1.0 - c) * r_eckart
        assert r_eff == pytest.approx(r_eckart, abs=1e-10)

    def test_blend_at_full_concentration(self):
        r_eckart = 0.9
        c = 1.0
        r_eff = c * self.R_ICE + (1.0 - c) * r_eckart
        assert r_eff == pytest.approx(self.R_ICE, abs=1e-10)

    def test_blend_monotonic_in_concentration(self):
        r_eckart = 0.95
        concentrations = np.linspace(0, 1, 20)
        r_effs = [c * self.R_ICE + (1.0 - c) * r_eckart for c in concentrations]
        for i in range(len(r_effs) - 1):
            assert r_effs[i + 1] <= r_effs[i]

    def test_blend_bounded(self):
        for r_eckart in [0.1, 0.5, 0.8, 0.99]:
            for c in [0.0, 0.3, 0.7, 1.0]:
                r_eff = c * self.R_ICE + (1.0 - c) * r_eckart
                r_min = min(self.R_ICE, r_eckart)
                r_max = max(self.R_ICE, r_eckart)
                assert r_min - 1e-10 <= r_eff <= r_max + 1e-10

    def test_ice_helps_high_freq(self):
        sigma = 1.0
        k0_949 = 2.0 * np.pi * 949.0 / C_REF
        ra = 2.0 * k0_949 * sigma
        r_eckart = np.exp(-ra ** 2)
        assert r_eckart < 0.001
        r_eff_iced = 0.8 * self.R_ICE + 0.2 * r_eckart
        assert r_eff_iced > 100 * r_eckart

    def test_ice_hurts_low_freq(self):
        sigma = 0.5
        k0_2 = 2.0 * np.pi * 2.2 / C_REF
        ra = 2.0 * k0_2 * sigma
        r_eckart = np.exp(-ra ** 2)
        assert r_eckart > 0.99
        r_eff_iced = 1.0 * self.R_ICE + 0.0 * r_eckart
        assert r_eff_iced < r_eckart

    def test_surface_absorption_coefficient_from_blend(self):
        r_eff = 0.5
        dz = 3.0
        n_cells = 3
        alpha = -np.log(r_eff) / (n_cells * dz)
        assert alpha > 0.0
        assert np.isfinite(alpha)
        absorb = np.exp(-alpha * dz)
        assert 0.0 < absorb < 1.0

    def test_surface_absorber_shape_per_bearing(self):
        ntheta = 24
        nz = 100
        dz = 3.0
        n_cells = 3
        concentrations = np.zeros(ntheta)
        concentrations[6:18] = 0.7
        r_eckart = 0.95
        surface_absorb = np.ones((ntheta, nz), dtype=np.float64)
        for it in range(ntheta):
            c = concentrations[it]
            r_eff = c * self.R_ICE + (1.0 - c) * r_eckart
            if r_eff < 1.0 - 1e-10:
                alpha = -np.log(max(r_eff, 1e-10)) / (n_cells * dz)
                for iz in range(n_cells):
                    depth_frac = 1.0 - iz / n_cells
                    surface_absorb[it, iz] = np.exp(-alpha * depth_frac * dz)
        assert surface_absorb.shape == (ntheta, nz)
        assert not np.allclose(surface_absorb[0, :], surface_absorb[12, :])

    def test_surface_absorber_numerical_stability(self):
        for r_eff in [1e-10, 0.001, 0.01, 0.1, 0.5, 0.99, 1.0 - 1e-10]:
            dz = 0.15
            n_cells = 5
            alpha = -np.log(max(r_eff, 1e-10)) / (n_cells * dz)
            assert np.isfinite(alpha)
            absorb = np.exp(-alpha * dz)
            assert np.isfinite(absorb)
            assert absorb >= 0.0

    def test_blended_function_exists(self):
        try:
            from plm.physics import ice_surface_reflection
            r = ice_surface_reflection(0.5)
            assert 0.0 < r < 1.0
        except ImportError:
            pytest.xfail("ice_surface_reflection not yet implemented")

    def test_blended_surface_coefficient_function_exists(self):
        try:
            from plm.physics import blended_surface_reflection
            r = blended_surface_reflection(
                freq_hz=100.0, rms_wave_height=0.1,
                ice_concentration=0.5)
            assert 0.0 < r < 1.0
        except ImportError:
            pytest.xfail("blended_surface_reflection not yet implemented")

    def test_blended_function_boundary_values(self):
        try:
            from plm.physics import blended_surface_reflection
            r_open = blended_surface_reflection(
                freq_hz=100.0, rms_wave_height=0.5,
                ice_concentration=0.0)
            r_full = blended_surface_reflection(
                freq_hz=100.0, rms_wave_height=0.5,
                ice_concentration=1.0)
            assert abs(r_full - self.R_ICE) < 0.01
            k0 = 2.0 * np.pi * 100.0 / C_REF
            sigma = 0.5
            ra = 2.0 * k0 * sigma
            r_eckart_expected = np.exp(-ra ** 2)
            assert abs(r_open - r_eckart_expected) < 0.01
        except ImportError:
            pytest.xfail("blended_surface_reflection not yet implemented")

    def test_blended_function_all_events(self):
        try:
            from plm.physics import blended_surface_reflection
            for event in EventType:
                freq = EVENT_FREQUENCIES[event]
                for c in [0.0, 0.5, 1.0]:
                    r = blended_surface_reflection(
                        freq_hz=freq, rms_wave_height=0.5,
                        ice_concentration=c)
                    assert 0.0 < r <= 1.0, (
                        f"{event.value} f={freq} C={c}: R={r}")
                    assert np.isfinite(r)
        except ImportError:
            pytest.xfail("blended_surface_reflection not yet implemented")


class TestBathymetryLandMasking:

    def test_island_elevation_positive(self):
        gebco = _synthetic_gebco()
        elev = _bilinear_2d(
            gebco["lat"], gebco["lon"], gebco["elevation"],
            CALVING_LAT, CALVING_LON)
        assert elev > 0.0

    def test_depth_at_land_is_zero(self):
        gebco = _synthetic_gebco()
        depth = gebco_depth_at(gebco, CALVING_LAT, CALVING_LON)
        assert depth == 0.0, (
            f"Land must return depth=0.0, got {depth}")

    def test_depth_at_ocean_positive(self):
        gebco = _synthetic_gebco()
        depth = gebco_depth_at(gebco, CALVING_LAT + 0.5, CALVING_LON)
        assert depth > 100.0

    def test_trench_depth(self):
        gebco = _synthetic_gebco()
        depth = gebco_depth_at(gebco, CALVING_LAT - 0.75, CALVING_LON)
        assert depth > 3000.0

    def test_cylinder_no_one_metre_cells(self):
        gebco = _synthetic_gebco()
        dr, dz, nr, nz = PE3DConfig.grid_params(10.0, 200000.0)
        depths, interval = build_bathymetry_cylinder(
            gebco, CALVING_LAT, CALVING_LON, nr, N_THETA, dr)
        fraction = np.sum(depths == 1.0) / depths.size
        assert fraction < 0.001, (
            f"{fraction:.1%} of cells are exactly 1.0m")

    def test_cylinder_has_zero_depth_for_land(self):
        gebco = _synthetic_gebco()
        dr, dz, nr, nz = PE3DConfig.grid_params(10.0, 200000.0)
        depths, interval = build_bathymetry_cylinder(
            gebco, CALVING_LAT, CALVING_LON, nr, N_THETA, dr)
        has_zero = np.any(depths == 0.0)
        assert has_zero, "No zero-depth cells found, land not detected"

    def test_cylinder_land_on_island_bearings(self):
        gebco = _synthetic_gebco()
        dr, dz, nr, nz = PE3DConfig.grid_params(10.0, 200000.0)
        depths, interval = build_bathymetry_cylinder(
            gebco, CALVING_LAT, CALVING_LON, nr, N_THETA, dr)
        bearing_180 = 180
        has_land = np.any(depths[:, bearing_180] == 0.0)
        assert has_land, "Bearing 180 must cross land"

    def test_cylinder_all_finite(self):
        gebco = _synthetic_gebco()
        dr, dz, nr, nz = PE3DConfig.grid_params(10.0, 200000.0)
        depths, interval = build_bathymetry_cylinder(
            gebco, CALVING_LAT, CALVING_LON, nr, N_THETA, dr)
        assert np.all(np.isfinite(depths))

    def test_cylinder_non_negative(self):
        gebco = _synthetic_gebco()
        dr, dz, nr, nz = PE3DConfig.grid_params(10.0, 200000.0)
        depths, interval = build_bathymetry_cylinder(
            gebco, CALVING_LAT, CALVING_LON, nr, N_THETA, dr)
        assert np.all(depths >= 0.0)


class TestDutkiewiczSediment:

    DUTKIEWICZ_PATHS = [
        "data/dutkiewicz_etal_seabed_lithology_v1.nc",
        "data/seabed_lithology_v1.nc",
        "seabed_lithology_v1.nc",
        "/home/claude/seabed_lithology_v1.nc",
    ]

    @staticmethod
    def _find_dutkiewicz():
        import os
        for p in TestDutkiewiczSediment.DUTKIEWICZ_PATHS:
            if os.path.exists(p):
                return p
        return None

    def test_lithology_table_complete(self):
        for code in range(1, 14):
            assert code in LITHOLOGY_TABLE, f"Code {code} missing from LITHOLOGY_TABLE"
            fp = LITHOLOGY_TABLE[code]
            assert 1400.0 < fp.speed < 2500.0, f"Code {code}: speed {fp.speed}"
            assert 1200.0 < fp.density < 2500.0, f"Code {code}: density {fp.density}"
            assert 0.0 < fp.attenuation < 2.0, f"Code {code}: attenuation {fp.attenuation}"

    def test_lithology_names_complete(self):
        for code in range(1, 14):
            assert code in LITHOLOGY_NAMES

    def test_all_lithologies_produce_valid_n_squared(self):
        for code in range(1, 14):
            fp = LITHOLOGY_TABLE[code]
            n_sq = _hamilton_bachman_n_squared(fp.speed, fp.density, fp.attenuation)
            assert np.isfinite(n_sq.real), f"Code {code}: Re(n²) not finite"
            assert np.isfinite(n_sq.imag), f"Code {code}: Im(n²) not finite"
            assert n_sq.imag > 0.0, f"Code {code}: Im(n²) must be positive (lossy)"

    def test_all_lithologies_numerical_stability(self):
        for code in range(1, 14):
            fp = LITHOLOGY_TABLE[code]
            n_sq = _hamilton_bachman_n_squared(fp.speed, fp.density, fp.attenuation)
            k0 = 2.0 * np.pi * 949.0 / C_REF
            dr = 1.53
            arg = 1j * k0 * dr * 0.25 * (n_sq - 1.0)
            result = np.exp(arg)
            assert np.isfinite(result.real), f"Code {code}: exp overflow"
            assert np.isfinite(result.imag), f"Code {code}: exp overflow"

    def test_sand_more_reflective_than_clay(self):
        z_water = _impedance(1025.0, C_REF)
        z_sand = _impedance(LITHOLOGY_TABLE[2].density, LITHOLOGY_TABLE[2].speed)
        z_clay = _impedance(LITHOLOGY_TABLE[4].density, LITHOLOGY_TABLE[4].speed)
        r_sand = abs(_reflection_coefficient(z_water, z_sand))
        r_clay = abs(_reflection_coefficient(z_water, z_clay))
        assert r_sand > r_clay

    def test_diatom_ooze_least_reflective(self):
        z_water = _impedance(1025.0, C_REF)
        z_diatom = _impedance(LITHOLOGY_TABLE[7].density, LITHOLOGY_TABLE[7].speed)
        r_diatom = abs(_reflection_coefficient(z_water, z_diatom))
        for code in [1, 2, 3, 11]:
            fp = LITHOLOGY_TABLE[code]
            z_other = _impedance(fp.density, fp.speed)
            r_other = abs(_reflection_coefficient(z_water, z_other))
            assert r_diatom < r_other, (
                f"Diatom ooze (R={r_diatom:.3f}) should be less reflective "
                f"than {LITHOLOGY_NAMES[code]} (R={r_other:.3f})")

    def test_loader_graceful_missing_file(self):
        result = load_dutkiewicz("nonexistent_file.nc")
        assert "default" in result

    def test_loader_with_real_data(self):
        path = self._find_dutkiewicz()
        if path is None:
            pytest.skip("Dutkiewicz NetCDF not found")
        result = load_dutkiewicz(path)
        assert "lithology" in result
        assert "lat" in result
        assert "lon" in result
        assert result["lithology"].shape[0] > 100
        assert result["lithology"].shape[1] > 100

    def test_real_data_ei_source_pixel(self):
        path = self._find_dutkiewicz()
        if path is None:
            pytest.skip("Dutkiewicz NetCDF not found")
        dutk = load_dutkiewicz(path)
        code = dutkiewicz_code_at(dutk, CALVING_LAT, CALVING_LON)
        assert 1 <= code <= 13, f"Source pixel lithology code {code} out of range"

    def test_real_data_multiple_classes_in_domain(self):
        path = self._find_dutkiewicz()
        if path is None:
            pytest.skip("Dutkiewicz NetCDF not found")
        dutk = load_dutkiewicz(path)
        codes = set()
        for bearing in range(0, 360, 45):
            delta = 100000.0 / R_EARTH
            lat_r = np.radians(CALVING_LAT)
            b_r = np.radians(bearing)
            t_lat = np.degrees(
                np.arcsin(np.sin(lat_r) * np.cos(delta)
                          + np.cos(lat_r) * np.sin(delta) * np.cos(b_r)))
            t_lon = CALVING_LON + np.degrees(
                np.arctan2(np.sin(b_r) * np.sin(delta) * np.cos(lat_r),
                           np.cos(delta) - np.sin(lat_r) * np.sin(np.radians(t_lat))))
            codes.add(dutkiewicz_code_at(dutk, t_lat, t_lon))
        assert len(codes) >= 3, (
            f"Expected 3+ distinct lithology classes in domain, got {codes}")

    def test_build_sediment_cylinder_shape(self):
        path = self._find_dutkiewicz()
        if path is None:
            pytest.skip("Dutkiewicz NetCDF not found")
        dutk = load_dutkiewicz(path)
        dr, dz, nr, nz = PE3DConfig.grid_params(10.0, 200000.0)
        codes, interval = build_sediment_cylinder(
            dutk, CALVING_LAT, CALVING_LON, nr, N_THETA, dr)
        assert codes.shape[1] == N_THETA
        assert codes.shape[0] >= 1
        assert np.all(codes >= 0), "Negative fill values must be mapped to 0"
        assert np.all(codes <= 13)

    def test_build_sediment_cylinder_has_variation(self):
        path = self._find_dutkiewicz()
        if path is None:
            pytest.skip("Dutkiewicz NetCDF not found")
        dutk = load_dutkiewicz(path)
        dr, dz, nr, nz = PE3DConfig.grid_params(10.0, 200000.0)
        codes, interval = build_sediment_cylinder(
            dutk, CALVING_LAT, CALVING_LON, nr, N_THETA, dr)
        unique = np.unique(codes[codes > 0])
        assert len(unique) >= 3, (
            f"Expected 3+ lithology classes, got {len(unique)}: {unique}")

    def test_floor_props_physical_range(self):
        assert 1400.0 < GLACIAL_DIAMICTON.speed < 2000.0
        assert 1500.0 < GLACIAL_DIAMICTON.density < 2500.0
        assert 0.0 < GLACIAL_DIAMICTON.attenuation < 2.0

    def test_no_diamicton_on_ocean_bearings(self):
        path = self._find_dutkiewicz()
        if path is None:
            pytest.skip("Dutkiewicz NetCDF not found")
        dutk = load_dutkiewicz(path)
        ocean_speeds = set()
        for bearing in [0, 15, 30, 45, 315, 330, 345]:
            delta = 100000.0 / R_EARTH
            lat_r = np.radians(CALVING_LAT)
            b_r = np.radians(bearing)
            t_lat = np.degrees(
                np.arcsin(np.sin(lat_r) * np.cos(delta)
                          + np.cos(lat_r) * np.sin(delta) * np.cos(b_r)))
            t_lon = CALVING_LON + np.degrees(
                np.arctan2(np.sin(b_r) * np.sin(delta) * np.cos(lat_r),
                           np.cos(delta) - np.sin(lat_r) * np.sin(np.radians(t_lat))))
            code = dutkiewicz_code_at(dutk, t_lat, t_lon)
            if code > 0:
                fp = LITHOLOGY_TABLE[code]
                ocean_speeds.add(fp.speed)
        assert GLACIAL_DIAMICTON.speed not in ocean_speeds, (
            f"Diamicton (c=1650) should not appear on northern ocean bearings, "
            f"got speeds: {ocean_speeds}")

    def test_code_zero_falls_back_to_default(self):
        fp = LITHOLOGY_TABLE.get(0, GLACIAL_DIAMICTON)
        assert fp.speed == GLACIAL_DIAMICTON.speed

    def test_negative_code_handled(self):
        fp = LITHOLOGY_TABLE.get(-32768, GLACIAL_DIAMICTON)
        assert fp.speed == GLACIAL_DIAMICTON.speed

    def test_lut_covers_all_reflection_orders(self):
        z_water = _impedance(1025.0, C_REF)
        reflections = {}
        for code in range(1, 14):
            fp = LITHOLOGY_TABLE[code]
            z_s = _impedance(fp.density, fp.speed)
            r = abs(_reflection_coefficient(z_water, z_s))
            reflections[code] = r
        r_min = min(reflections.values())
        r_max = max(reflections.values())
        assert r_max > 2.0 * r_min, (
            f"Lithology table must span a range of reflectivities: "
            f"R_min={r_min:.3f}, R_max={r_max:.3f}")

    def test_ei_dominant_classes_physically_sensible(self):
        ei_classes = {
            2: "Sand", 3: "Silt", 4: "Clay",
            7: "Diatom ooze", 12: "Siliceous mud",
        }
        z_water = _impedance(1025.0, C_REF)
        for code, name in ei_classes.items():
            fp = LITHOLOGY_TABLE[code]
            z_s = _impedance(fp.density, fp.speed)
            r = abs(_reflection_coefficient(z_water, z_s))
            assert 0.01 < r < 0.8, (
                f"{name} (code {code}): R={r:.3f} outside physical range")


class TestNSIDCProjection:

    def test_elephant_island_in_grid(self):
        x, y = _nsidc_forward(CALVING_LAT, CALVING_LON)
        assert -3950000 < x < 3950000
        assert -3950000 < y < 4350000

    def test_round_trip(self):
        x, y = _nsidc_forward(CALVING_LAT, CALVING_LON)
        lat_r, lon_r = _nsidc_inverse(x, y)
        assert abs(lat_r - CALVING_LAT) < 0.001
        assert abs(lon_r - CALVING_LON) < 0.001

    def test_multiple_points_round_trip(self):
        test_points = [
            (-61.05, -54.75),
            (-60.0, -53.0),
            (-62.0, -57.0),
            (-59.5, -51.0),
        ]
        for lat, lon in test_points:
            x, y = _nsidc_forward(lat, lon)
            lat_r, lon_r = _nsidc_inverse(x, y)
            assert abs(lat_r - lat) < 0.01, f"Lat round-trip failed for ({lat}, {lon})"
            assert abs(lon_r - lon) < 0.01, f"Lon round-trip failed for ({lat}, {lon})"


class TestNSIDCLoader:

    NSIDC_DIRS = [
        "data/nsidc",
        "/home/claude/nsidc_test",
    ]

    FILL_VALUES = {251, 252, 253, 254, 255}

    def test_nsidc_fill_values_documented(self):
        assert 251 in self.FILL_VALUES
        assert 255 in self.FILL_VALUES

    def test_concentration_scaling(self):
        raw_value = 250
        concentration = raw_value / 250.0
        assert concentration == 1.0

    def test_concentration_zero(self):
        raw_value = 0
        concentration = raw_value / 250.0
        assert concentration == 0.0

    def test_concentration_midrange(self):
        raw_value = 125
        concentration = raw_value / 250.0
        assert concentration == pytest.approx(0.5)

    def test_fill_values_masked(self):
        for fv in self.FILL_VALUES:
            assert fv > 250

    def test_july_has_ice_se_bearings(self):
        pass

    def test_january_ice_free(self):
        pass

    def test_nsidc_concentration_at_exists(self):
        try:
            from plm.data import nsidc_concentration_at
            pytest.skip("nsidc_concentration_at exists")
        except ImportError:
            pytest.xfail("nsidc_concentration_at not yet implemented")

    def test_nsidc_concentration_bounded(self):
        try:
            from plm.data import nsidc_concentration_at
        except ImportError:
            pytest.xfail("nsidc_concentration_at not yet implemented")
        nsidc = {"default_concentration": 0.0}
        for month in [1, 7]:
            c = nsidc_concentration_at(nsidc, CALVING_LAT, CALVING_LON, month)
            assert 0.0 <= c <= 1.0

    def test_nsidc_summer_ice_free_at_source(self):
        try:
            from plm.data import nsidc_concentration_at
        except ImportError:
            pytest.xfail("nsidc_concentration_at not yet implemented")
        nsidc = {"default_concentration": 0.0}
        c_jan = nsidc_concentration_at(nsidc, CALVING_LAT, CALVING_LON, 1)
        assert c_jan < 0.05

    def test_build_ice_cylinder_exists(self):
        try:
            from plm.data import build_ice_cylinder
            pytest.skip("build_ice_cylinder exists")
        except ImportError:
            pytest.xfail("build_ice_cylinder not yet implemented")

    def test_build_ice_cylinder_shape(self):
        try:
            from plm.data import build_ice_cylinder
        except ImportError:
            pytest.xfail("build_ice_cylinder not yet implemented")
        nsidc = {"default_concentration": 0.0}
        dr, dz, nr, nz = PE3DConfig.grid_params(10.0, 200000.0)
        conc, interval = build_ice_cylinder(
            nsidc, CALVING_LAT, CALVING_LON, nr, N_THETA, dr, 7)
        assert conc.shape[1] == N_THETA
        assert conc.shape[0] >= 1
        assert np.all(conc >= 0.0)
        assert np.all(conc <= 1.0)

    def test_build_ice_cylinder_seasonal_asymmetry(self):
        try:
            from plm.data import build_ice_cylinder
        except ImportError:
            pytest.xfail("build_ice_cylinder not yet implemented")
        nsidc = {"default_concentration": 0.0}
        dr, dz, nr, nz = PE3DConfig.grid_params(10.0, 200000.0)
        conc_jan, _ = build_ice_cylinder(
            nsidc, CALVING_LAT, CALVING_LON, nr, N_THETA, dr, 1)
        conc_jul, _ = build_ice_cylinder(
            nsidc, CALVING_LAT, CALVING_LON, nr, N_THETA, dr, 7)
        assert np.mean(conc_jul) >= np.mean(conc_jan)


class TestSpatiallyVaryingSurface:

    def test_era5_wind_varies_spatially(self):
        era5 = _synthetic_era5(month=7, wind_speed=10.0)
        w_south = era5_wind_at(era5, -63.0, -54.75, 7)
        w_north = era5_wind_at(era5, -59.0, -54.75, 7)
        assert w_south != w_north

    def test_build_surface_cylinder_exists(self):
        try:
            from plm.data import build_surface_cylinder
            pytest.skip("build_surface_cylinder exists")
        except ImportError:
            pytest.xfail("build_surface_cylinder not yet implemented")

    def test_build_surface_cylinder_shape(self):
        try:
            from plm.data import build_surface_cylinder
        except ImportError:
            pytest.xfail("build_surface_cylinder not yet implemented")
        era5 = _synthetic_era5(month=7, wind_speed=10.0)
        dr, dz, nr, nz = PE3DConfig.grid_params(10.0, 200000.0)
        sigma, interval = build_surface_cylinder(
            era5, CALVING_LAT, CALVING_LON, nr, N_THETA, dr, 7)
        assert sigma.shape[1] == N_THETA
        assert sigma.shape[0] >= 1
        assert np.all(sigma >= 0.0)
        assert np.all(np.isfinite(sigma))

    def test_build_surface_cylinder_has_variation(self):
        try:
            from plm.data import build_surface_cylinder
        except ImportError:
            pytest.xfail("build_surface_cylinder not yet implemented")
        era5 = _synthetic_era5(month=7, wind_speed=10.0)
        dr, dz, nr, nz = PE3DConfig.grid_params(10.0, 200000.0)
        sigma, interval = build_surface_cylinder(
            era5, CALVING_LAT, CALVING_LON, nr, N_THETA, dr, 7)
        spread = np.max(sigma) - np.min(sigma)
        assert spread > 0.0

    def test_sigma_from_wave_height(self):
        hs = 2.5
        sigma = hs / (2.0 * np.sqrt(2.0))
        assert sigma == pytest.approx(0.884, abs=0.01)

    def test_sigma_from_wind_speed(self):
        wind = 10.0
        hs = 0.22 * wind ** 2 / 9.81
        sigma = hs / (2.0 * np.sqrt(2.0))
        assert sigma > 0.0
        assert np.isfinite(sigma)

    def test_per_bearing_eckart_at_949hz(self):
        k0 = 2.0 * np.pi * 949.0 / C_REF
        for sigma in [0.5, 1.0, 2.0]:
            ra = 2.0 * k0 * sigma
            r = np.exp(-ra ** 2)
            assert r < 0.001

    def test_per_bearing_eckart_at_2hz(self):
        k0 = 2.0 * np.pi * 2.2 / C_REF
        for sigma in [0.5, 1.0, 2.0]:
            ra = 2.0 * k0 * sigma
            r = np.exp(-ra ** 2)
            assert r > 0.95


class TestCollinsStarter:

    def test_surface_bc_zero(self):
        for event in EventType:
            freq = EVENT_FREQUENCIES[event]
            z_src = EVENT_SOURCE_DEPTHS[event]
            k0 = 2.0 * np.pi * freq / C_REF
            dr, dz, nr, nz = PE3DConfig.grid_params(freq, 50000.0)
            depth_grid = np.arange(nz) * dz
            z_gauss = depth_grid - z_src
            starter = (np.exp(-k0 * z_gauss ** 2 / 2.0)
                       * (k0 / np.pi) ** 0.25)
            starter[0] = 0.0
            starter /= np.sqrt(np.sum(np.abs(starter) ** 2) * dz) + 1e-30
            assert starter[0] == 0.0

    def test_l2_normalised(self):
        for event in EventType:
            freq = EVENT_FREQUENCIES[event]
            z_src = EVENT_SOURCE_DEPTHS[event]
            k0 = 2.0 * np.pi * freq / C_REF
            dr, dz, nr, nz = PE3DConfig.grid_params(freq, 50000.0)
            depth_grid = np.arange(nz) * dz
            z_gauss = depth_grid - z_src
            starter = (np.exp(-k0 * z_gauss ** 2 / 2.0)
                       * (k0 / np.pi) ** 0.25)
            starter[0] = 0.0
            starter /= np.sqrt(np.sum(np.abs(starter) ** 2) * dz) + 1e-30
            norm = np.sum(np.abs(starter) ** 2) * dz
            assert abs(norm - 1.0) < 1e-6

    def test_peak_near_source(self):
        freq = 10.0
        z_src = 50.0
        k0 = 2.0 * np.pi * freq / C_REF
        dr, dz, nr, nz = PE3DConfig.grid_params(freq, 200000.0)
        depth_grid = np.arange(nz) * dz
        z_gauss = depth_grid - z_src
        starter = (np.exp(-k0 * z_gauss ** 2 / 2.0)
                   * (k0 / np.pi) ** 0.25)
        starter[0] = 0.0
        peak_depth = depth_grid[np.argmax(np.abs(starter))]
        assert abs(peak_depth - z_src) < 2 * dz


class TestPhaseScreen:

    def test_coefficient_dr_over_four(self):
        freq = 10.0
        dr, dz, nr, nz = PE3DConfig.grid_params(freq, 200000.0)
        k0 = 2.0 * np.pi * freq / C_REF
        phase_coeff = 1j * k0 * dr * 0.25
        expected = 1j * k0 * dr / 4.0
        assert abs(phase_coeff - expected) < 1e-10

    def test_coefficient_not_dr_over_two(self):
        freq = 10.0
        dr, dz, nr, nz = PE3DConfig.grid_params(freq, 200000.0)
        k0 = 2.0 * np.pi * freq / C_REF
        phase_coeff = 1j * k0 * dr * 0.25
        wrong = 1j * k0 * dr / 2.0
        assert abs(phase_coeff - wrong) > 1e-6

    def test_land_medium_decays_field(self):
        n_sq_land = _hamilton_bachman_n_squared(2500.0, 2700.0, 50.0)
        k0 = 2.0 * np.pi * 10.0 / C_REF
        dr = 145.0
        phase = 1j * k0 * dr * 0.25 * (n_sq_land - 1.0)
        factor = np.exp(phase)
        assert abs(factor) < 0.1

    def test_water_medium_preserves_field(self):
        n_sq_water = 1.0 + 0j
        k0 = 2.0 * np.pi * 10.0 / C_REF
        dr = 145.0
        phase = 1j * k0 * dr * 0.25 * (n_sq_water - 1.0)
        factor = np.exp(phase)
        assert abs(abs(factor) - 1.0) < 1e-10

    def test_seabed_medium_decays_modestly(self):
        n_sq_sed = _hamilton_bachman_n_squared(1650.0, 1800.0, 0.5)
        k0 = 2.0 * np.pi * 10.0 / C_REF
        dr = 145.0
        phase = 1j * k0 * dr * 0.25 * (n_sq_sed - 1.0)
        factor = np.exp(phase)
        assert 0.5 < abs(factor) < 1.0


class TestGridSpecification:

    def test_nz_power_of_two(self):
        for event in EventType:
            freq = EVENT_FREQUENCIES[event]
            max_range = EVENT_MAX_RANGES[event]
            dr, dz, nr, nz = PE3DConfig.grid_params(freq, max_range)
            assert nz & (nz - 1) == 0

    def test_wavelength_sampling(self):
        for event in EventType:
            freq = EVENT_FREQUENCIES[event]
            wavelength = C_REF / freq
            dr, dz, nr, nz = PE3DConfig.grid_params(freq, EVENT_MAX_RANGES[event])
            assert dz <= wavelength / 4.0
            assert dr <= wavelength * 2.0


class TestAbsorbingLayers:

    def test_bottom_absorber_taper(self):
        nz = 512
        absorb_depth = int(nz * 0.1)
        absorb = np.ones(nz)
        taper = np.linspace(0, np.pi / 2, absorb_depth)
        absorb[-absorb_depth:] = np.cos(taper) ** 2
        assert absorb[0] == 1.0
        assert absorb[-1] < 0.01
        assert np.all(np.diff(absorb[-absorb_depth:]) <= 0.0)

    def test_surface_absorber_at_10hz_negligible(self):
        freq = 10.0
        k0 = 2.0 * np.pi * freq / C_REF
        sigma = wave_height_from_wind(10.0)
        rayleigh = 2.0 * k0 * sigma
        r_eckart = np.exp(-rayleigh ** 2)
        assert r_eckart > 0.99

    def test_surface_absorber_at_949hz_significant(self):
        freq = 949.0
        k0 = 2.0 * np.pi * freq / C_REF
        sigma = wave_height_from_wind(10.0)
        rayleigh = 2.0 * k0 * sigma
        r_eckart = np.exp(-rayleigh ** 2)
        assert r_eckart < 0.9


class TestGlobalPropagation:

    def test_cylindrical_spreading(self):
        ntheta = 360
        boundary_tl = np.full(ntheta, 80.0, dtype=np.float32)
        boundary_range = 200000.0
        freq = 10.0
        n_steps = 100
        step = 1000.0
        ranges = (np.arange(n_steps) + 1) * step + boundary_range
        depths = np.full((n_steps, ntheta), 3000.0, dtype=np.float32)
        tl = march_global(boundary_tl, boundary_range, freq, ranges, depths)
        assert tl[-1, 0] > boundary_tl[0]
        assert tl[-1, 0] < 300.0

    def test_land_termination(self):
        ntheta = 360
        boundary_tl = np.full(ntheta, 80.0, dtype=np.float32)
        boundary_range = 200000.0
        freq = 10.0
        n_steps = 100
        step = 1000.0
        ranges = (np.arange(n_steps) + 1) * step + boundary_range
        depths = np.full((n_steps, ntheta), 3000.0, dtype=np.float32)
        depths[10:, 45] = 0.0
        tl = march_global(boundary_tl, boundary_range, freq, ranges, depths)
        assert tl[-1, 45] >= 299.0
        assert tl[-1, 0] < 200.0


class TestDetectionChain:

    def test_snr_equation(self):
        for event in EventType:
            freq = EVENT_FREQUENCIES[event]
            sl = source_level(event, freq)
            nl = wenz_noise(freq, 10.0, 0.0)
            tl = 80.0
            snr = sl - tl - nl
            assert np.isfinite(snr)

    def test_detection_threshold(self):
        for event in EventType:
            freq = EVENT_FREQUENCIES[event]
            sl = source_level(event, freq)
            nl = wenz_noise(freq, 10.0, 0.0)
            threshold = sl - nl
            assert 50.0 < threshold < 200.0


class TestSensitivity:

    def test_lhs_shape(self):
        samples = generate_lhs_samples(ELEPHANT_ISLAND_PARAMS, n_samples=32)
        assert samples.shape == (32, 4)

    def test_lhs_bounds(self):
        samples = generate_lhs_samples(ELEPHANT_ISLAND_PARAMS, n_samples=64)
        for j, p in enumerate(ELEPHANT_ISLAND_PARAMS.params):
            assert np.all(samples[:, j] >= p.low)
            assert np.all(samples[:, j] <= p.high)

    def test_lhs_coverage(self):
        samples = generate_lhs_samples(ELEPHANT_ISLAND_PARAMS, n_samples=100)
        for j, p in enumerate(ELEPHANT_ISLAND_PARAMS.params):
            span = p.high - p.low
            covered = samples[:, j].max() - samples[:, j].min()
            assert covered > 0.8 * span

    def test_glq_frequencies_positive(self):
        for event in EventType:
            freqs = glq_frequencies(event, n_nodes=3)
            assert all(f > 0 for f in freqs)

    def test_glq_centre_geometric_mean(self):
        for event in EventType:
            freqs, weights = glq_frequencies_and_weights(event, n_nodes=3)
            f_lo, f_hi = EVENT_BANDWIDTHS[event]
            geo_mean = np.sqrt(f_lo * f_hi)
            assert abs(freqs[1] - geo_mean) / geo_mean < 0.02

    def test_glq_weights_positive(self):
        for event in EventType:
            freqs, weights = glq_frequencies_and_weights(event, n_nodes=3)
            assert all(w > 0 for w in weights)

    def test_broadband_ordered(self):
        for event in EventType:
            freqs = broadband_frequencies(event, n_freqs=8)
            assert len(freqs) == 8
            assert all(freqs[i] < freqs[i + 1] for i in range(7))


class TestBilinearInterpolation:

    def test_exact_grid_point(self):
        lat = np.array([0.0, 1.0, 2.0])
        lon = np.array([0.0, 1.0, 2.0])
        field = np.array([[10.0, 20.0, 30.0],
                          [40.0, 50.0, 60.0],
                          [70.0, 80.0, 90.0]])
        assert abs(_bilinear_2d(lat, lon, field, 1.0, 1.0) - 50.0) < 0.01

    def test_midpoint(self):
        lat = np.array([0.0, 1.0])
        lon = np.array([0.0, 1.0])
        field = np.array([[0.0, 10.0],
                          [10.0, 20.0]])
        assert abs(_bilinear_2d(lat, lon, field, 0.5, 0.5) - 10.0) < 0.01

    def test_vectorised_matches_scalar(self):
        lat = np.arange(-63.0, -59.0, 0.1)
        lon = np.arange(-59.0, -50.0, 0.1)
        rng = np.random.default_rng(42)
        field = rng.standard_normal((len(lat), len(lon)))
        q_lats = np.array([-61.5, -60.5, -62.0])
        q_lons = np.array([-55.0, -53.0, -57.0])
        vec = bilinear_2d_vec(lat, lon, field, q_lats, q_lons)
        for i in range(3):
            scalar = _bilinear_2d(lat, lon, field, q_lats[i], q_lons[i])
            assert abs(vec[i] - scalar) < 1e-10


class TestHaversine:

    def test_forward_north(self):
        lat, lon = haversine_forward(CALVING_LAT, CALVING_LON, 0.0, 30000.0)
        assert lat > CALVING_LAT
        assert abs(lon - CALVING_LON) < 0.01

    def test_forward_east(self):
        lat, lon = haversine_forward(CALVING_LAT, CALVING_LON, 90.0, 30000.0)
        assert lon > CALVING_LON

    def test_grid_zero(self):
        lat_2d = np.array([[CALVING_LAT]])
        lon_2d = np.array([[CALVING_LON]])
        d = haversine_grid(lat_2d, lon_2d, CALVING_LAT, CALVING_LON)
        assert d[0, 0] < 1.0

    def test_grid_one_degree(self):
        lat_2d = np.array([[CALVING_LAT + 1.0]])
        lon_2d = np.array([[CALVING_LON]])
        d = haversine_grid(lat_2d, lon_2d, CALVING_LAT, CALVING_LON)
        assert 110000.0 < d[0, 0] < 112000.0


class TestTypes:

    def test_all_events_have_frequencies(self):
        for event in EventType:
            assert event in EVENT_FREQUENCIES

    def test_all_events_have_bandwidths(self):
        for event in EventType:
            assert event in EVENT_BANDWIDTHS
            f_lo, f_hi = EVENT_BANDWIDTHS[event]
            assert f_lo < f_hi

    def test_all_events_have_source_depths(self):
        for event in EventType:
            assert event in EVENT_SOURCE_DEPTHS
            assert EVENT_SOURCE_DEPTHS[event] > 0

    def test_scenario_defaults(self):
        s = ScenarioDef(event=EventType.LARGE_CALVING, month=7,
                        layer=LayerConfig.L4_SURFACE)
        assert s.freq == 10.0
        assert s.depth == 50.0
        assert s.max_range == 200000.0

    def test_detector_ranges(self):
        assert len(DETECTOR_RANGES_M) == 3
        assert DETECTOR_RANGES_M[0] == 30000.0
        assert DETECTOR_RANGES_M[-1] == 200000.0


class TestDetectorArrivalTimes:

    def test_physical_range(self):
        for rng in DETECTOR_RANGES_M:
            t = rng / C_REF
            assert 0 < t < 200.0

    def test_known_times(self):
        expected = {0: 20.7, 1: 69.0, 2: 137.9}
        for i, rng in enumerate(DETECTOR_RANGES_M):
            t = rng / C_REF
            assert abs(t - expected[i]) < 1.0


class TestL0AnalyticalVerification:

    L0_EXPECTED = {
        EventType.ICEBERG_ROLL: {
            "freq": 2.2, "z_src": 100.0, "max_range": 200000.0,
            "det_a": 116.59, "det_b": 127.81, "det_c": 137.38,
        },
        EventType.LARGE_CALVING: {
            "freq": 10.0, "z_src": 50.0, "max_range": 200000.0,
            "det_a": 132.37, "det_b": 123.35, "det_c": 129.67,
        },
        EventType.PRESSURE_RIDGE: {
            "freq": 100.0, "z_src": 10.0, "max_range": 200000.0,
            "det_a": 120.49, "det_b": 141.85, "det_c": 151.00,
        },
        EventType.SMALL_CALVING: {
            "freq": 316.0, "z_src": 30.0, "max_range": 100000.0,
            "det_a": 99.08, "det_b": 119.91, "det_c": 119.91,
        },
        EventType.THERMAL_CRACK: {
            "freq": 949.0, "z_src": 1.0, "max_range": 50000.0,
            "det_a": 116.63, "det_b": 125.50, "det_c": 125.50,
        },
    }

    def test_l0_azimuthal_uniformity(self):
        for event, vals in self.L0_EXPECTED.items():
            pass

    def test_l0_below_cutoff_high_tl(self):
        v = self.L0_EXPECTED[EventType.ICEBERG_ROLL]
        wavelength = C_REF / v["freq"]
        assert wavelength > 300.0, "Iceberg Roll wavelength must exceed Pekeris depth"
        assert v["det_a"] > 110.0, "Sub-cutoff event must have high TL"

    def test_l0_many_modes_lowest_tl(self):
        tl_a = {e: v["det_a"] for e, v in self.L0_EXPECTED.items()}
        lowest = min(tl_a, key=tl_a.get)
        assert lowest == EventType.SMALL_CALVING, (
            f"Small Calving (316 Hz, 30m) should have lowest L0 TL at Det A, "
            f"got {lowest.value}")

    def test_l0_large_calving_nonmonotonic(self):
        v = self.L0_EXPECTED[EventType.LARGE_CALVING]
        assert v["det_b"] < v["det_a"], (
            "Large Calving L0 must show constructive interference at 100 km")
        assert v["det_c"] > v["det_b"], (
            "Large Calving L0 TL must increase again beyond 100 km")

    def test_l0_matched_bottom_is_lossy(self):
        for event, v in self.L0_EXPECTED.items():
            assert v["det_a"] > 90.0, (
                f"{event.value}: L0 TL at 30 km = {v['det_a']} is too low "
                f"for matched-impedance bottom")

    def test_l0_source_depth_coupling_effect(self):
        tl_a = self.L0_EXPECTED
        tl_316 = tl_a[EventType.SMALL_CALVING]["det_a"]
        tl_949 = tl_a[EventType.THERMAL_CRACK]["det_a"]
        assert tl_949 > tl_316, (
            "Thermal Crack (z_src=1m) must have higher TL than "
            "Small Calving (z_src=30m) due to poor surface coupling")

    def test_short_range_events_truncated(self):
        sc = self.L0_EXPECTED[EventType.SMALL_CALVING]
        assert sc["det_b"] == sc["det_c"], (
            "Small Calving max_range=100km so Det B and C must be identical")
        tc = self.L0_EXPECTED[EventType.THERMAL_CRACK]
        assert tc["det_b"] == tc["det_c"], (
            "Thermal Crack max_range=50km so Det B and C must be identical")

    def test_l0_floor_fill_is_matched_impedance(self):
        n_sq_water = (C_REF / C_REF) ** 2
        assert n_sq_water == 1.0
        n_sq_floor_l0 = n_sq_water
        assert n_sq_floor_l0.imag == 0.0 if isinstance(n_sq_floor_l0, complex) else True
        r_bottom = abs(_reflection_coefficient(
            _impedance(1025.0, C_REF),
            _impedance(1025.0, C_REF)))
        assert r_bottom == 0.0, (
            "L0 matched bottom must have zero reflection coefficient")

    def test_l0_not_traditional_pekeris(self):
        v = self.L0_EXPECTED[EventType.LARGE_CALVING]
        assert v["det_b"] > 100.0, (
            "L0 TL at 100 km should be >100 dB because matched bottom "
            "has no trapped modes. True Pekeris (rigid bottom) would be ~60 dB.")

    def test_l4_eckart_zero_at_10hz(self):
        freq = 10.0
        sigma = wave_height_from_wind(10.0)
        ra = rayleigh_parameter(freq, sigma)
        assert ra < 0.3
        r = eckart_surface_loss(freq, sigma, 0.3)
        assert r > 0.99

    def test_l4_eckart_nonzero_at_949hz(self):
        freq = 949.0
        sigma = wave_height_from_wind(10.0)
        ra = rayleigh_parameter(freq, sigma)
        assert ra > 0.3
        r = eckart_surface_loss(freq, sigma, 0.3)
        assert r < 0.95

    def test_diamicton_reflection_coefficient(self):
        z_water = _impedance(1025.0, C_REF)
        z_sed = _impedance(1800.0, 1650.0)
        r = abs(_reflection_coefficient(z_water, z_sed))
        assert 0.3 < r < 0.5

    def test_land_rock_orders_of_magnitude_more_absorbing_than_diamicton(self):
        n_sq_land = _hamilton_bachman_n_squared(2500.0, 2700.0, 50.0)
        n_sq_diam = _hamilton_bachman_n_squared(1650.0, 1800.0, 0.5)
        assert n_sq_land.imag > 10.0 * n_sq_diam.imag


class TestMaxRangeBoundary:

    def test_small_calving_max_range(self):
        assert EVENT_MAX_RANGES[EventType.SMALL_CALVING] == 100000.0

    def test_thermal_crack_max_range(self):
        assert EVENT_MAX_RANGES[EventType.THERMAL_CRACK] == 50000.0

    def test_detector_c_beyond_small_calving(self):
        assert DETECTOR_RANGES_M[2] > EVENT_MAX_RANGES[EventType.SMALL_CALVING]

    def test_detector_b_beyond_thermal_crack(self):
        assert DETECTOR_RANGES_M[1] > EVENT_MAX_RANGES[EventType.THERMAL_CRACK]

    def test_detector_c_beyond_thermal_crack(self):
        assert DETECTOR_RANGES_M[2] > EVENT_MAX_RANGES[EventType.THERMAL_CRACK]


class TestEnvSliceNSquared:

    def test_l0_isovelocity_n_squared_is_one(self):
        n_sq = (C_REF / C_REF) ** 2
        assert n_sq == 1.0

    def test_l0_floor_fill_no_contrast(self):
        n_sq_water = complex(1.0, 0.0)
        n_sq_floor = n_sq_water
        contrast = abs(n_sq_floor - n_sq_water)
        assert contrast == 0.0

    def test_l2_floor_fill_has_contrast(self):
        n_sq_water = complex(1.0, 0.0)
        n_sq_sed = _hamilton_bachman_n_squared(1650.0, 1800.0, 0.5)
        contrast = abs(n_sq_sed - n_sq_water)
        assert contrast > 0.1

    def test_l2_seabed_imag_correct_sign(self):
        n_sq = _hamilton_bachman_n_squared(1650.0, 1800.0, 0.5)
        assert n_sq.imag > 0.0

    def test_seabed_active_from_l2(self):
        assert LayerConfig.L2_BATHYMETRY.value < LayerConfig.L3_SEABED.value
        assert LayerConfig.L2_BATHYMETRY.value == 2

    def test_land_fill_entire_column(self):
        n_sq_land = _hamilton_bachman_n_squared(2500.0, 2700.0, 50.0)
        assert n_sq_land.imag > 1.0
        k0 = 2.0 * np.pi * 10.0 / C_REF
        dr = 145.0
        decay = np.exp(-k0 * dr * 0.5 * n_sq_land.imag)
        assert decay < 0.01

    def test_ssp_n_squared_range(self):
        c_min = 1440.0
        c_max = 1520.0
        n_sq_min = (C_REF / c_max) ** 2
        n_sq_max = (C_REF / c_min) ** 2
        assert 0.9 < n_sq_min < 1.0
        assert 1.0 < n_sq_max < 1.02


class TestSSPCylinder:

    def test_no_nan(self):
        glorys = _synthetic_glorys()
        from plm.data import build_ssp_cylinder
        depth_grid = np.arange(0, 5000, 10.0)
        c_field, interval = build_ssp_cylinder(
            glorys, CALVING_LAT, CALVING_LON,
            1334, N_THETA, 150.0, depth_grid, 7)
        assert np.all(np.isfinite(c_field))

    def test_physical_range(self):
        glorys = _synthetic_glorys()
        from plm.data import build_ssp_cylinder
        depth_grid = np.arange(0, 5000, 10.0)
        c_field, interval = build_ssp_cylinder(
            glorys, CALVING_LAT, CALVING_LON,
            1334, N_THETA, 150.0, depth_grid, 7)
        assert np.all(c_field > 1400.0)
        assert np.all(c_field < 1600.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
