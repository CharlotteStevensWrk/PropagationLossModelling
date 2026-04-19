"""
Module: types
Description: Frozen dataclasses, enumerations, and configuration for the propagation loss model.
"""
from __future__ import annotations
import enum
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


class EventType(enum.Enum):
    ICEBERG_ROLL = "iceberg_roll"
    LARGE_CALVING = "large_calving"
    PRESSURE_RIDGE = "pressure_ridge"
    SMALL_CALVING = "small_calving"
    THERMAL_CRACK = "thermal_crack"


class LayerConfig(enum.Enum):
    L0_PEKERIS = 0
    L1_SSP = 1
    L2_BATHYMETRY = 2
    L3_SEABED = 3
    L4_SURFACE = 4


EVENT_FREQUENCIES = {
    EventType.ICEBERG_ROLL: 2.2,
    EventType.LARGE_CALVING: 10.0,
    EventType.PRESSURE_RIDGE: 100.0,
    EventType.SMALL_CALVING: 316.0,
    EventType.THERMAL_CRACK: 949.0,
}

EVENT_BANDWIDTHS = {
    EventType.ICEBERG_ROLL: (0.5, 10.0),
    EventType.LARGE_CALVING: (1.0, 100.0),
    EventType.PRESSURE_RIDGE: (20.0, 500.0),
    EventType.SMALL_CALVING: (100.0, 1000.0),
    EventType.THERMAL_CRACK: (300.0, 3000.0),
}

EVENT_SOURCE_DEPTHS = {
    EventType.ICEBERG_ROLL: 100.0,
    EventType.LARGE_CALVING: 50.0,
    EventType.PRESSURE_RIDGE: 10.0,
    EventType.SMALL_CALVING: 30.0,
    EventType.THERMAL_CRACK: 1.0,
}

EVENT_MAX_RANGES = {
    EventType.ICEBERG_ROLL: 200000.0,
    EventType.LARGE_CALVING: 200000.0,
    EventType.PRESSURE_RIDGE: 200000.0,
    EventType.SMALL_CALVING: 100000.0,
    EventType.THERMAL_CRACK: 50000.0,
}

ICEBERG_ROLL_VARIANTS = [
    (1.0, "1p0hz", "1.0 Hz"),
    (5.0, "5p0hz", "5.0 Hz"),
]

ICEBERG_ROLL_ALL_FREQS = [
    (2.2, None, "2.2 Hz"),
    (1.0, "1p0hz", "1.0 Hz"),
    (5.0, "5p0hz", "5.0 Hz"),
]

DETECTOR_RANGES_M = [30000.0, 100000.0, 200000.0]
DETECTOR_COLOURS = ["#000000", "#c0c0c0", "#ff00ff"]
DETECTOR_LABELS = ["A", "B", "C"]

GLOBAL_MAX_RANGE_M = 20000e3
GLOBAL_STEP_M = 1000.0
GLOBAL_MODE_STRIP_DB_PER_KM = 3.0
GLOBAL_LAND_TL = 300.0
GLOBAL_SUBSAMPLE = 4

CALVING_LAT = -61.05
CALVING_LON = -54.75
R_EARTH = 6371e3
SOUND_SPEED_REF = 1450.0
RECEIVER_DEPTH = 150.0

N_THETA = 360
BEARING_STEP = 1.0
WAVEGUIDE_BEARINGS = list(range(0, 360, 15))

MONTH_LABELS = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December",
}


@dataclass(frozen=True)
class SSProfile:
    depths: np.ndarray
    speeds: np.ndarray


@dataclass(frozen=True)
class Bathymetry:
    ranges: np.ndarray
    depths: np.ndarray


@dataclass(frozen=True)
class FloorProperties:
    speed: float = 1650.0
    density: float = 1800.0
    attenuation: float = 0.5


@dataclass(frozen=True)
class IceBoundary:
    has_ice: bool = False
    concentration: float = 0.0
    thickness: float = 0.0


@dataclass(frozen=True)
class Source:
    depth: float = 50.0
    freq: float = 10.0


@dataclass(frozen=True)
class Receiver:
    depth: float = RECEIVER_DEPTH
    range: float = 50000.0


GLACIAL_DIAMICTON = FloorProperties(
    speed=1650.0, density=1800.0, attenuation=0.5)

LAND_ROCK = FloorProperties(
    speed=2500.0, density=2700.0, attenuation=50.0)

LITHOLOGY_TABLE = {
    1:  FloorProperties(speed=1800.0, density=2100.0, attenuation=0.60),
    2:  FloorProperties(speed=1749.0, density=1941.0, attenuation=0.88),
    3:  FloorProperties(speed=1579.0, density=1727.0, attenuation=0.50),
    4:  FloorProperties(speed=1503.0, density=1441.0, attenuation=0.15),
    5:  FloorProperties(speed=1549.0, density=1500.0, attenuation=0.50),
    6:  FloorProperties(speed=1490.0, density=1370.0, attenuation=0.40),
    7:  FloorProperties(speed=1470.0, density=1340.0, attenuation=0.35),
    8:  FloorProperties(speed=1490.0, density=1400.0, attenuation=0.40),
    9:  FloorProperties(speed=1520.0, density=1450.0, attenuation=0.45),
    10: FloorProperties(speed=1600.0, density=1700.0, attenuation=0.50),
    11: FloorProperties(speed=1800.0, density=2200.0, attenuation=0.40),
    12: FloorProperties(speed=1520.0, density=1490.0, attenuation=0.35),
    13: FloorProperties(speed=1549.0, density=1500.0, attenuation=0.50),
}

LITHOLOGY_NAMES = {
    1: "Gravel", 2: "Sand", 3: "Silt", 4: "Clay",
    5: "Calcareous ooze", 6: "Radiolarian ooze", 7: "Diatom ooze",
    8: "Sponge spicules", 9: "Mixed ite ooze", 10: "Shells/coral",
    11: "Ash/volcanic", 12: "Siliceous mud", 13: "Fine calcarite",
}

NO_ICE = IceBoundary(has_ice=False, concentration=0.0, thickness=0.0)


@dataclass(frozen=True)
class PE3DConfig:
    n_theta: int = N_THETA
    c_ref: float = SOUND_SPEED_REF
    n_pade: int = 1
    absorb_fraction: float = 0.1

    @staticmethod
    def for_freq(freq: float, max_range: float = 200000.0) -> PE3DConfig:
        return PE3DConfig()

    @staticmethod
    def grid_params(freq: float, max_range: float, max_depth: float = 5000.0):
        wavelength = SOUND_SPEED_REF / freq
        dz = min(max(wavelength / 5.0, 0.05), 10.0)  # PRODUCTION: 10m cap
        dr = min(max(wavelength, 1.0), 200.0)
        nz = int(np.ceil(max_depth / dz))
        nr = int(np.ceil(max_range / dr))
        nz_pow2 = int(2 ** np.ceil(np.log2(nz)))
        return dr, dz, nr, nz_pow2


@dataclass
class PrecomputeIndex:
    events: list
    months: list
    layers: list
    waveguide_bearings: list
    detector_ranges_m: list
    gebco_path: str = ""
    glorys_path: str = ""
    era5_path: str = ""
    nsidc_path: str = ""


@dataclass
class ScenarioDef:
    event: EventType
    month: int
    layer: LayerConfig
    freq: float = 0.0
    depth: float = 0.0
    max_range: float = 0.0

    def __post_init__(self):
        if self.freq == 0.0:
            self.freq = EVENT_FREQUENCIES[self.event]
        if self.depth == 0.0:
            self.depth = EVENT_SOURCE_DEPTHS[self.event]
        if self.max_range == 0.0:
            self.max_range = EVENT_MAX_RANGES[self.event]


BASELINE_SCENARIOS = []
for ev in EventType:
    for m in [1, 4, 7, 10, 12]:
        BASELINE_SCENARIOS.append(ScenarioDef(
            event=ev, month=m, layer=LayerConfig.L4_SURFACE))
