"""
Module: physics
Description: Peer-reviewed acoustic equations for sound speed, absorption, ambient noise, surface scattering, and ice event source spectra.
"""
from __future__ import annotations
import numpy as np
from .types import EventType, FloorProperties, GLACIAL_DIAMICTON


def mackenzie_speed(temperature: float, salinity: float, depth: float) -> float:
    T = temperature
    S = salinity
    D = depth
    c = (1448.96
         + 4.591 * T
         - 0.05304 * T ** 2
         + 2.374e-4 * T ** 3
         + 1.340 * (S - 35.0)
         + 1.630e-2 * D
         + 1.675e-7 * D ** 2
         - 1.025e-2 * T * (S - 35.0)
         - 7.139e-13 * T * D ** 3)
    return c


def mackenzie_speed_profile(temperatures, salinities, depths):
    T = np.asarray(temperatures, dtype=np.float64)
    S = np.asarray(salinities, dtype=np.float64)
    D = np.asarray(depths, dtype=np.float64)
    c = (1448.96
         + 4.591 * T
         - 0.05304 * T ** 2
         + 2.374e-4 * T ** 3
         + 1.340 * (S - 35.0)
         + 1.630e-2 * D
         + 1.675e-7 * D ** 2
         - 1.025e-2 * T * (S - 35.0)
         - 7.139e-13 * T * D ** 3)
    return c


def mk_ssp(depths, temperatures, salinities):
    from .types import SSProfile
    d = np.asarray(depths, dtype=np.float64)
    c = mackenzie_speed_profile(temperatures, salinities, d)
    return SSProfile(depths=d, speeds=c)


def ainslie_absorption(freq_hz: float, temperature: float = 2.0,
                       salinity: float = 34.7, depth: float = 100.0,
                       ph: float = 8.1) -> float:
    f = freq_hz / 1000.0
    T = temperature
    S = salinity
    D = depth / 1000.0

    f1 = 0.78 * np.sqrt(S / 35.0) * np.exp(T / 26.0)
    f2 = 42.0 * np.exp(T / 17.0)

    alpha = (0.106 * f1 * f ** 2 / (f1 ** 2 + f ** 2) * np.exp((ph - 8.0) / 0.56)
             + 0.52 * (1.0 + T / 43.0) * (S / 35.0)
             * f2 * f ** 2 / (f2 ** 2 + f ** 2) * np.exp(-D / 6.0)
             + 0.00049 * f ** 2 * np.exp(-(T / 27.0 + D / 17.0)))
    return alpha


def wenz_noise(freq_hz: float, wind_speed: float = 10.0,
               ice_concentration: float = 0.0) -> float:
    f = max(freq_hz, 0.1)
    nl_shipping = 40.0 + 20.0 * (1.5 - np.log10(f))
    nl_wind = (44.0 + 23.0 * (1.5 - np.log10(f))
               + 10.0 * np.log10(1.0 + (wind_speed / 7.0) ** 3))
    nl_thermal = -15.0 + 20.0 * np.log10(f)

    nl_linear = (10.0 ** (nl_shipping / 10.0)
                 + 10.0 ** (nl_wind / 10.0)
                 + 10.0 ** (nl_thermal / 10.0))
    nl_total = 10.0 * np.log10(nl_linear)

    if ice_concentration > 0.01:
        wind_suppression = 10.0 * np.log10(1.0 + (wind_speed / 7.0) ** 3) * ice_concentration
        nl_total -= wind_suppression

    return nl_total


def source_level(event: EventType, freq: float) -> float:
    sl_peak = {
        EventType.ICEBERG_ROLL: 158.0,
        EventType.LARGE_CALVING: 170.0,
        EventType.PRESSURE_RIDGE: 155.0,
        EventType.SMALL_CALVING: 145.0,
        EventType.THERMAL_CRACK: 130.0,
    }
    centre = {
        EventType.ICEBERG_ROLL: 2.2,
        EventType.LARGE_CALVING: 10.0,
        EventType.PRESSURE_RIDGE: 100.0,
        EventType.SMALL_CALVING: 316.0,
        EventType.THERMAL_CRACK: 949.0,
    }
    bandwidth_octaves = {
        EventType.ICEBERG_ROLL: 4.3,
        EventType.LARGE_CALVING: 6.6,
        EventType.PRESSURE_RIDGE: 4.6,
        EventType.SMALL_CALVING: 3.3,
        EventType.THERMAL_CRACK: 3.3,
    }

    f0 = centre[event]
    bw = bandwidth_octaves[event]
    sl0 = sl_peak[event]

    log_ratio = np.log2(max(freq, 0.01) / f0)
    rolloff = (log_ratio / (bw / 2.0)) ** 2
    return sl0 - 3.0 * rolloff


def eckart_surface_loss(freq_hz: float, rms_wave_height: float,
                        grazing_angle_rad: float) -> float:
    if rms_wave_height < 1e-6 or grazing_angle_rad < 1e-6:
        return 1.0
    k = 2.0 * np.pi * freq_hz / 1450.0
    rayleigh = 2.0 * k * rms_wave_height * np.sin(grazing_angle_rad)
    return np.exp(-rayleigh ** 2)


def rayleigh_parameter(freq_hz: float, rms_wave_height: float) -> float:
    k = 2.0 * np.pi * freq_hz / 1450.0
    return 2.0 * k * rms_wave_height


def wave_height_from_wind(wind_speed: float) -> float:
    hs = 0.22 * wind_speed ** 2 / 9.81
    return hs / (2.0 * np.sqrt(2.0))


RHO_ICE = 917.0
C_ICE = 3500.0
Z_ICE = RHO_ICE * C_ICE
Z_WATER = 1025.0 * 1450.0
R_ICE = (Z_ICE - Z_WATER) / (Z_ICE + Z_WATER)


def ice_surface_reflection(concentration: float) -> float:
    return concentration * R_ICE + (1.0 - concentration) * 1.0


def blended_surface_reflection(freq_hz: float, rms_wave_height: float,
                                ice_concentration: float) -> float:
    k = 2.0 * np.pi * freq_hz / 1450.0
    ra = 2.0 * k * rms_wave_height
    r_eckart = np.exp(-min(ra * ra, 500.0))
    return ice_concentration * R_ICE + (1.0 - ice_concentration) * r_eckart
