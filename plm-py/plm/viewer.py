"""
Module: viewer
Description: Five-tab interactive matplotlib viewer with full-screen map, sniper configuration overlay, orthographic global projection, and TL/RL/SNR display modes.
"""
from __future__ import annotations
import io
import sys
import json
import pickle
import numpy as np
from pathlib import Path
from scipy.interpolate import RegularGridInterpolator
from .types import (
    EventType, LayerConfig,
    EVENT_FREQUENCIES, EVENT_SOURCE_DEPTHS, EVENT_MAX_RANGES,
    CALVING_LAT, CALVING_LON, R_EARTH, SOUND_SPEED_REF,
    RECEIVER_DEPTH, DETECTOR_RANGES_M,
    DETECTOR_LABELS, WAVEGUIDE_BEARINGS, MONTH_LABELS,
    N_THETA, BEARING_STEP, Bathymetry, GLOBAL_LAND_TL,
    ICEBERG_ROLL_ALL_FREQS,
)
from .physics import (
    source_level, wenz_noise, wave_height_from_wind,
    ainslie_absorption, mackenzie_speed_profile,
)
from .data import (
    load_gebco, subset_gebco, haversine_forward, haversine_grid,
    extract_transect, load_nsidc, nsidc_concentration_at,
)

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

DATA_DIR = Path("data")
PRECOMPUTED_DIR = DATA_DIR / "precomputed"
LAYERS_DIR = PRECOMPUTED_DIR / "layers"
TIMELAPSE_DIR = PRECOMPUTED_DIR / "timelapse"
SURROGATES_DIR = PRECOMPUTED_DIR / "surrogates"
GLOBAL_DIR = PRECOMPUTED_DIR / "global"

GEBCO_50_BOUNDS = {
    "lat_min": -61.5, "lat_max": -60.6,
    "lon_min": -55.7, "lon_max": -53.8,
}
GEBCO_200_BOUNDS = {
    "lat_min": -63.0, "lat_max": -59.0,
    "lon_min": -59.0, "lon_max": -50.5,
}

LAND_DEPTH_THRESHOLD = 0.5
TL_PHYSICAL_MIN = 30.0
TL_PHYSICAL_MAX = 150.0

_BG = "#0a0e1a"
_FG = "#e2e8f0"
_TEXT = "#94a3b8"
_FAINT = "#64748b"
_ACCENT = "#06b6d4"
_PANEL = "#1e293b"
_SOURCE = "#f59e0b"
_DETECT = "#39ff14"
_GREEN = "#a3e635"
_SEABED = "#8b7355"
_TAB_ON = "#1e40af"
_TAB_OFF = "#1e293b"
_SNIPER_BG = "#1e293b"
_SNIPER_BORDER = "#334155"
_SNIPER_ACTIVE = "#1e40af"
_SNIPER_INACTIVE = "#0f172a"
_SNIPER_CLOSE = "#ef4444"
_DETECTOR_VIS = ["#ffffff", "#00e5ff", "#ff2d78"]

_EVENT_FULL = {
    EventType.ICEBERG_ROLL: "Iceberg Roll",
    EventType.LARGE_CALVING: "Large Calving",
    EventType.PRESSURE_RIDGE: "Pressure Ridge",
    EventType.SMALL_CALVING: "Small Calving",
    EventType.THERMAL_CRACK: "Thermal Crack",
}

_MONTH_THREE = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

_ISOBATH_DEPTHS = [100, 500, 1000, 2000, 3000]

_LAYER_DESCRIPTIONS = {
    LayerConfig.L0_PEKERIS: "Pekeris Waveguide",
    LayerConfig.L1_SSP: "Sound Speed Profile",
    LayerConfig.L2_BATHYMETRY: "Bathymetry",
    LayerConfig.L3_SEABED: "Seabed",
    LayerConfig.L4_SURFACE: "Surface Roughness",
}

_SSP_DEPTHS = np.array([0, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000])
_SSP_TEMPS = np.array([-1.0, -1.6, -1.2, 0.5, 1.2, 1.8, 2.0, 1.9, 1.2, 0.5])
_SSP_SALS = np.array([33.8, 34.0, 34.2, 34.4, 34.5, 34.6, 34.65, 34.7, 34.72, 34.73])



def _select_backend():
    matplotlib.rcParams["toolbar"] = "None"
    for backend in ["QtAgg", "Qt5Agg", "TkAgg", "GTK4Agg", "macosx"]:
        try:
            matplotlib.use(backend)
            return backend
        except Exception:
            continue
    try:
        matplotlib.use("Agg")
        return None
    except Exception:
        return None


def _bath_cmap():
    colours = [
        "#6b7d8e", "#5a6f82", "#4a6078", "#3d5470",
        "#314866", "#273d5a", "#1e3250", "#172845",
        "#11203a", "#0c1830", "#081225", "#050e1c",
    ]
    return LinearSegmentedColormap.from_list("bath", colours, N=256)


def _land_cmap():
    colours = ["#080808", "#0c0c0c", "#111111", "#141414"]
    return LinearSegmentedColormap.from_list("land", colours, N=64)


def _tl_cmap():
    colours = ["#6a0dad", "#8b12c4", "#b5179e", "#d42a6b",
               "#e0520e", "#e87d0e", "#f0a811", "#fde724"]
    return LinearSegmentedColormap.from_list("tl", colours, N=256)


def _snr_cmap():
    colours = ["#3a3a5c", "#5a5a7a", "#8a8a9e", "#c0c0c8",
               "#f0f0e0", "#f0c850", "#e88a10", "#e0520e", "#d42020"]
    return LinearSegmentedColormap.from_list("snr", colours, N=256)


def _event_label(event):
    return event.value.replace("_", " ").title()


def _antarctic_ssp():
    speeds = mackenzie_speed_profile(_SSP_TEMPS, _SSP_SALS, _SSP_DEPTHS)
    channel = _SSP_DEPTHS[np.argmin(speeds)]
    return _SSP_DEPTHS, speeds, channel


def _is_land_obstructed(gebco, bearing, max_range_km=200.0):
    try:
        bath = extract_transect(
            gebco, CALVING_LAT, CALVING_LON, bearing,
            max_range_km=max_range_km, n_points=200)
        return bool(np.any(bath.depths < LAND_DEPTH_THRESHOLD))
    except Exception:
        return False


class Viewer:

    def __init__(self, gebco_path: str = None):
        self.gebco_path = gebco_path
        self.gebco = None
        self.gebco_full = None
        self.current_tab = 0
        self.current_event = EventType.LARGE_CALVING
        self.current_month = 7
        self.current_layer = LayerConfig.L4_SURFACE
        self.current_bearing = 0
        self.current_zoom = 200
        self.show_bath = True
        self.show_tl = True
        self.show_detect = True
        self.display_mode = "RL"
        self.timelapse_playing = False
        self.timelapse_frame = 0
        self.sniper_visible = False

        self.duplex = False
        self.sniper_pane = "A"
        self.event_b = EventType.LARGE_CALVING
        self.month_b = 7
        self.layer_b = LayerConfig.L3_SEABED
        self.display_b = "RL"
        self.show_bath_b = True
        self.show_tl_b = True
        self.show_detect_b = True
        self.zoom_b = 200

        self.iceberg_freq_tag = None
        self.iceberg_freq_label = "2.2 Hz"
        self.freq_select_visible = False

        self.precomputed_available = PRECOMPUTED_DIR.exists()
        self.index = self._load_index()
        self.land_bearings = set()
        self.nsidc = None

        self._tab3_lines = []
        self._tab3_scroll_offset = 0
        self._tab3_visible_lines = 50
        self._console_busy = False

        self._detect_contour = None
        self._tl_geo_cache = None
        self._base_bg = None

        self._sniper_rects = []

    def show(self):
        chosen = _select_backend()
        if chosen is None:
            print("  WARNING: No interactive backend.", flush=True)

        self._load_bathymetry()
        self._precompute_polar_mapping()
        self._compute_land_bearings()
        self._load_nsidc()

        self.fig = plt.figure(figsize=(16, 9), facecolor=_BG)
        self.fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

        self._build_header()
        self._build_plan_view()
        self._build_waveguide()
        self._build_timelapse()
        self._build_global()
        self._build_console()
        self._build_sniper()
        self._build_freq_select()

        self.fig.canvas.mpl_connect("key_press_event", self._on_key_press)
        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.fig.canvas.mpl_connect(
            "button_release_event", self._on_click)

        self._show_tab(0)
        plt.show()

    def _load_index(self):
        path = PRECOMPUTED_DIR / "index.json"
        if path.exists():
            with open(str(path)) as f:
                return json.load(f)
        return {"events": [], "months": [], "layers": [],
                "waveguide_bearings": [], "n_timelapse_freqs": 3}

    def _wind_for_month(self):
        mw = self.index.get("monthly_wind")
        if mw is None:
            return 10.0
        key = str(self.current_month)
        if key not in mw:
            return 10.0
        return mw[key]

    def _load_bathymetry(self):
        b = GEBCO_200_BOUNDS
        if self.gebco_path and Path(self.gebco_path).exists():
            self.gebco = load_gebco(
                self.gebco_path,
                lat_min=b["lat_min"], lat_max=b["lat_max"],
                lon_min=b["lon_min"], lon_max=b["lon_max"])
        else:
            candidates = list(DATA_DIR.glob("GEBCO*.nc"))
            if candidates:
                self.gebco = load_gebco(
                    str(candidates[0]),
                    lat_min=b["lat_min"], lat_max=b["lat_max"],
                    lon_min=b["lon_min"], lon_max=b["lon_max"])

        if self.gebco is not None:
            self.gebco_full = self.gebco
        else:
            raise RuntimeError(
                "No GEBCO bathymetry file found. "
                "Place GEBCO_2025_200km.nc in data/")

        self.lats = self.gebco_full["lat"]
        self.lons = self.gebco_full["lon"]
        self.elevation = self.gebco_full["elevation"]
        self.depths = np.maximum(-self.elevation, 0.0)
        self.lon_2d, self.lat_2d = np.meshgrid(self.lons, self.lats)

    def _precompute_polar_mapping(self):
        self._geo_dist = haversine_grid(
            self.lat_2d, self.lon_2d, CALVING_LAT, CALVING_LON)
        dlon = np.radians(self.lon_2d - CALVING_LON)
        y = np.sin(dlon) * np.cos(np.radians(self.lat_2d))
        x = (np.cos(np.radians(CALVING_LAT))
             * np.sin(np.radians(self.lat_2d))
             - np.sin(np.radians(CALVING_LAT))
             * np.cos(np.radians(self.lat_2d))
             * np.cos(dlon))
        self._geo_bearing = np.degrees(np.arctan2(y, x)) % 360.0
        self._geo_itheta = self._geo_bearing.astype(np.int32) % N_THETA
        self._geo_dist_flat = self._geo_dist.ravel()
        self._geo_itheta_flat = self._geo_itheta.ravel()
        self._geo_shape = self._geo_dist.shape

    def _compute_land_bearings(self):
        self.land_bearings = set()
        gebco_src = self.gebco if self.gebco is not None else self.gebco_full
        for bearing in range(0, 360, int(BEARING_STEP)):
            if _is_land_obstructed(gebco_src, bearing):
                self.land_bearings.add(bearing)

    def _load_nsidc(self):
        nsidc_dir = DATA_DIR / "nsidc"
        if nsidc_dir.is_dir():
            try:
                self.nsidc = load_nsidc(str(nsidc_dir))
                if "grids" in self.nsidc:
                    months = sorted(self.nsidc["grids"].keys())
                    print(f"  NSIDC loaded: months {months}")
            except Exception as e:
                print(f"  NSIDC load failed: {e}")
                self.nsidc = None

    def _ice_at_source(self, month):
        if self.nsidc is None:
            return 0.0
        return nsidc_concentration_at(
            self.nsidc, CALVING_LAT, CALVING_LON, month)

    def _ice_at_bearing(self, bearing, range_m, month):
        if self.nsidc is None:
            return 0.0
        lat, lon = haversine_forward(
            CALVING_LAT, CALVING_LON, bearing, range_m)
        return nsidc_concentration_at(self.nsidc, lat, lon, month)

    def _bearing_nl_array(self, freq, wind, month):
        nl_arr = np.empty(N_THETA, dtype=np.float64)
        rep_range = 100000.0
        for itheta in range(N_THETA):
            ice_c = self._ice_at_bearing(itheta, rep_range, month)
            nl_arr[itheta] = wenz_noise(freq, wind, ice_c)
        return nl_arr

    def _build_header(self):
        self.tab_buttons = []
        tab_names = ["Plan View", "Waveguide", "Timelapse", "Global", "Console"]
        for i, name in enumerate(tab_names):
            ax = self.fig.add_axes(
                [0.005 + i * 0.068, 0.955, 0.063, 0.035],
                facecolor=_TAB_OFF)
            btn = Button(ax, name, color=_TAB_OFF, hovercolor=_TAB_ON)
            btn.label.set_color(_FG)
            btn.label.set_fontsize(7)
            btn.on_clicked(lambda _, idx=i: self._show_tab(idx))
            self.tab_buttons.append((ax, btn))

        self.title_text = self.fig.text(
            0.35, 0.975, "", ha="left", va="center",
            color=_FG, fontsize=12, fontweight="bold")
        self.subtitle_text = self.fig.text(
            0.35, 0.955, "", ha="left", va="center",
            color=_TEXT, fontsize=9)

        ax_quit = self.fig.add_axes(
            [0.93, 0.955, 0.06, 0.035], facecolor="#7f1d1d")
        self.btn_quit = Button(ax_quit, "Quit",
                               color="#7f1d1d", hovercolor="#991b1b")
        self.btn_quit.label.set_color(_FG)
        self.btn_quit.on_clicked(lambda _: plt.close(self.fig))

        ax_sniper = self.fig.add_axes(
            [0.005, 0.005, 0.04, 0.03], facecolor=_PANEL)
        self.btn_sniper = Button(ax_sniper, "Esc",
                                 color=_PANEL, hovercolor=_TAB_ON)
        self.btn_sniper.label.set_color(_ACCENT)
        self.btn_sniper.label.set_fontsize(8)
        self.btn_sniper.on_clicked(lambda _: self._toggle_sniper())

        self.ax_freq_select_btn = self.fig.add_axes(
            [0.05, 0.005, 0.06, 0.03], facecolor=_PANEL)
        self.btn_freq_select = Button(
            self.ax_freq_select_btn, "Select",
            color=_PANEL, hovercolor=_TAB_ON)
        self.btn_freq_select.label.set_color("#22d3ee")
        self.btn_freq_select.label.set_fontsize(8)
        self.btn_freq_select.on_clicked(
            lambda _: self._toggle_freq_select())
        self.ax_freq_select_btn.set_visible(False)

        self.ax_duplex = self.fig.add_axes(
            [0.87, 0.955, 0.05, 0.035], facecolor=_PANEL)
        self.btn_duplex = Button(self.ax_duplex, "1",
                                  color=_PANEL, hovercolor=_TAB_ON)
        self.btn_duplex.label.set_color(_ACCENT)
        self.btn_duplex.label.set_fontsize(9)
        self.btn_duplex.label.set_fontweight("bold")
        self.btn_duplex.on_clicked(lambda _: self._toggle_duplex())

    def _build_plan_view(self):
        self.ax_map = self.fig.add_axes(
            [0.06, 0.04, 0.68, 0.90], facecolor=_BG)
        self.ax_map.set_visible(False)

        self.ax_cbar = self.fig.add_axes(
            [0.75, 0.12, 0.012, 0.58], facecolor=_BG)
        self.ax_cbar.set_visible(False)

        self.ax_info = self.fig.add_axes(
            [0.79, 0.04, 0.19, 0.90], facecolor=_PANEL)
        self.ax_info.set_visible(False)
        self.ax_info.set_xticks([])
        self.ax_info.set_yticks([])
        for spine in self.ax_info.spines.values():
            spine.set_color(_SNIPER_BORDER)

        self.ax_map_b = self.fig.add_axes(
            [0.52, 0.04, 0.46, 0.90], facecolor=_BG)
        self.ax_map_b.set_visible(False)

        self.ax_cbar_b = self.fig.add_axes(
            [0.95, 0.12, 0.012, 0.58], facecolor=_BG)
        self.ax_cbar_b.set_visible(False)

        self.zoom_btns_a = []
        self._zoom_btn_a_single = []
        self._zoom_btn_a_duplex = []
        for i, (label, km) in enumerate([("50 km", 50), ("200 km", 200)]):
            pos_s = [0.28 + i * 0.10, 0.005, 0.08, 0.028]
            pos_d = [0.10 + i * 0.10, 0.005, 0.08, 0.028]
            ax = self.fig.add_axes([0, 0, 0, 0], facecolor=_PANEL)
            ax.set_visible(False)
            btn = Button(ax, label, color=_PANEL, hovercolor=_TAB_ON)
            btn.label.set_color(_FG)
            btn.label.set_fontsize(7)
            btn.on_clicked(lambda _, z=km: self._set_zoom_a(z))
            self.zoom_btns_a.append((ax, btn))
            self._zoom_btn_a_single.append(pos_s)
            self._zoom_btn_a_duplex.append(pos_d)

        self.zoom_btns_b = []
        self._zoom_btn_b_pos = []
        for i, (label, km) in enumerate([("50 km", 50), ("200 km", 200)]):
            pos = [0.59 + i * 0.10, 0.005, 0.08, 0.028]
            ax = self.fig.add_axes([0, 0, 0, 0], facecolor=_PANEL)
            ax.set_visible(False)
            btn = Button(ax, label, color=_PANEL, hovercolor=_TAB_ON)
            btn.label.set_color(_FG)
            btn.label.set_fontsize(7)
            btn.on_clicked(lambda _, z=km: self._set_zoom_b(z))
            self.zoom_btns_b.append((ax, btn))
            self._zoom_btn_b_pos.append(pos)

    def _build_waveguide(self):
        self.ax_wg_ssp = self.fig.add_axes(
            [0.06, 0.10, 0.07, 0.78], facecolor=_BG)
        self.ax_wg_ssp.set_visible(False)

        self.ax_wg = self.fig.add_axes(
            [0.15, 0.10, 0.50, 0.78], facecolor=_BG)
        self.ax_wg.set_visible(False)

        self.ax_wg_cbar = self.fig.add_axes(
            [0.66, 0.15, 0.012, 0.55], facecolor=_BG)
        self.ax_wg_cbar.set_visible(False)

        self.ax_wg_info = self.fig.add_axes(
            [0.70, 0.10, 0.27, 0.78], facecolor=_PANEL)
        self.ax_wg_info.set_visible(False)
        self.ax_wg_info.set_xticks([])
        self.ax_wg_info.set_yticks([])

        self.wg_bearing_btns = []
        self._wg_btn_positions = []
        compass = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
        bearings = [0, 45, 90, 135, 180, 225, 270, 315]
        for i, (label, brg) in enumerate(zip(compass, bearings)):
            pos = [0.15 + i * 0.055, 0.02, 0.05, 0.04]
            ax = self.fig.add_axes(
                [0, 0, 0, 0],
                facecolor=_PANEL)
            ax.set_visible(False)
            btn = Button(ax, label, color=_PANEL, hovercolor=_TAB_ON)
            btn.label.set_color(_FG)
            btn.label.set_fontsize(8)
            btn.on_clicked(
                lambda _, b=brg: self._set_bearing(b))
            self.wg_bearing_btns.append((ax, btn))
            self._wg_btn_positions.append(pos)

        for arrow_label, delta in [("\u25c0", -15), ("\u25b6", 15)]:
            pos = [0.15 + len(compass) * 0.055 + (0 if delta < 0 else 0.045),
                   0.02, 0.04, 0.04]
            ax = self.fig.add_axes(
                [0, 0, 0, 0], facecolor=_PANEL)
            ax.set_visible(False)
            btn = Button(ax, arrow_label, color=_PANEL, hovercolor=_TAB_ON)
            btn.label.set_color(_FG)
            btn.on_clicked(
                lambda _, d=delta: self._set_bearing(
                    (self.current_bearing + d) % 360))
            self.wg_bearing_btns.append((ax, btn))
            self._wg_btn_positions.append(pos)

    def _build_timelapse(self):
        self.ax_tl_plan = self.fig.add_axes(
            [0.06, 0.50, 0.55, 0.38], facecolor=_BG)
        self.ax_tl_plan.set_visible(False)

        self.ax_tl_wg = self.fig.add_axes(
            [0.06, 0.06, 0.55, 0.38], facecolor=_BG)
        self.ax_tl_wg.set_visible(False)

        self.ax_tl_ctrl = self.fig.add_axes(
            [0.65, 0.50, 0.32, 0.35], facecolor=_PANEL)
        self.ax_tl_ctrl.set_visible(False)
        self.ax_tl_ctrl.set_xticks([])
        self.ax_tl_ctrl.set_yticks([])
        self.tl_clock_text = self.ax_tl_ctrl.text(
            0.5, 0.7, "t = 0.0 s",
            ha="center", va="center", color=_ACCENT,
            fontsize=16, fontweight="bold",
            transform=self.ax_tl_ctrl.transAxes)
        self.tl_event_text = self.ax_tl_ctrl.text(
            0.5, 0.3, "", ha="center", va="center",
            color=_FG, fontsize=10,
            transform=self.ax_tl_ctrl.transAxes)

        self.ax_tl_play = self.fig.add_axes(
            [0, 0, 0, 0], facecolor=_PANEL)
        self._tl_play_pos = [0.65, 0.42, 0.10, 0.05]
        self.ax_tl_play.set_visible(False)
        self.btn_play = Button(
            self.ax_tl_play, "Play",
            color=_PANEL, hovercolor=_TAB_ON)
        self.btn_play.label.set_color(_FG)
        self.btn_play.on_clicked(lambda _: self._toggle_timelapse())

        self.ax_tl_step = self.fig.add_axes(
            [0, 0, 0, 0], facecolor=_PANEL)
        self._tl_step_pos = [0.77, 0.42, 0.10, 0.05]
        self.ax_tl_step.set_visible(False)
        self.btn_step = Button(
            self.ax_tl_step, "Step",
            color=_PANEL, hovercolor=_TAB_ON)
        self.btn_step.label.set_color(_FG)
        self.btn_step.on_clicked(lambda _: self._step_timelapse(1))

    def _build_global(self):
        self.ax_globe = self.fig.add_axes(
            [0.02, 0.04, 0.70, 0.90], facecolor=_BG)
        self.ax_globe.set_visible(False)
        self.ax_globe.set_xticks([])
        self.ax_globe.set_yticks([])

        self.ax_globe_cbar = self.fig.add_axes(
            [0.73, 0.12, 0.012, 0.58], facecolor=_BG)
        self.ax_globe_cbar.set_visible(False)

        self.ax_globe_info = self.fig.add_axes(
            [0.77, 0.04, 0.21, 0.90], facecolor=_PANEL)
        self.ax_globe_info.set_visible(False)
        self.ax_globe_info.set_xticks([])
        self.ax_globe_info.set_yticks([])
        for spine in self.ax_globe_info.spines.values():
            spine.set_color(_SNIPER_BORDER)

        self._globe_cache = {}

    def _build_console(self):
        self.ax_console = self.fig.add_axes(
            [0.06, 0.10, 0.88, 0.78], facecolor="#0c1222")
        self.ax_console.set_visible(False)
        self.ax_console.set_xticks([])
        self.ax_console.set_yticks([])
        for spine in self.ax_console.spines.values():
            spine.set_color(_FAINT)

        self.console_btns = []
        self._console_btn_positions = []
        btn_labels = ["TL Ring", "Detection", "Sobol",
                       "PE Direct", "Validate", "Copy", "Clear"]
        btn_actions = [
            self._run_console_tl_ring,
            self._run_console_detect,
            self._run_console_sobol,
            self._run_console_pe_direct,
            self._run_console_validate,
            self._run_console_copy,
            self._run_console_clear,
        ]
        for i, (label, action) in enumerate(
                zip(btn_labels, btn_actions)):
            pos = [0.06 + i * 0.082, 0.02, 0.078, 0.05]
            ax = self.fig.add_axes(
                [0, 0, 0, 0],
                facecolor=_PANEL)
            ax.set_visible(False)
            btn = Button(ax, label, color=_PANEL, hovercolor=_TAB_ON)
            btn.label.set_color(_FG)
            btn.label.set_fontsize(8)
            btn.on_clicked(lambda _, a=action: a())
            self.console_btns.append((ax, btn))
            self._console_btn_positions.append(pos)

    def _build_sniper(self):
        self.ax_sniper_bg = self.fig.add_axes(
            [0, 0, 0, 0], facecolor="none", zorder=100)
        self.ax_sniper_bg.set_visible(False)
        self.ax_sniper_bg.set_xticks([])
        self.ax_sniper_bg.set_yticks([])
        self.ax_sniper_bg.patch.set_alpha(0)
        for spine in self.ax_sniper_bg.spines.values():
            spine.set_visible(False)

        self.ax_sniper = self.fig.add_axes(
            [0, 0, 0, 0],
            facecolor=_SNIPER_BG, zorder=101)
        self.ax_sniper.set_visible(False)
        self.ax_sniper.set_xticks([])
        self.ax_sniper.set_yticks([])
        for spine in self.ax_sniper.spines.values():
            spine.set_color(_SNIPER_BORDER)
            spine.set_linewidth(2)

    def _build_freq_select(self):
        self.ax_freq_overlay = self.fig.add_axes(
            [0, 0, 0, 0],
            facecolor=_SNIPER_BG, zorder=102)
        self.ax_freq_overlay.set_visible(False)
        self.ax_freq_overlay.set_xticks([])
        self.ax_freq_overlay.set_yticks([])
        for spine in self.ax_freq_overlay.spines.values():
            spine.set_color(_SNIPER_BORDER)
            spine.set_linewidth(2)
        self._freq_overlay_rects = []

    def _refresh_sniper(self):
        self.ax_sniper.clear()
        self.ax_sniper.set_facecolor(_SNIPER_BG)
        self.ax_sniper.set_xticks([])
        self.ax_sniper.set_yticks([])
        for spine in self.ax_sniper.spines.values():
            spine.set_color(_SNIPER_BORDER)
            spine.set_linewidth(2)
        self.ax_sniper.set_xlim(0, 1)
        self.ax_sniper.set_ylim(0, 1)
        self._sniper_rects = []

        self.ax_sniper.text(
            0.5, 0.96, "CONFIGURATION",
            ha="center", va="top", color=_ACCENT,
            fontsize=12, fontweight="bold",
            transform=self.ax_sniper.transAxes)
        self.ax_sniper.text(
            0.95, 0.96, "X",
            ha="center", va="top", color=_SNIPER_CLOSE,
            fontsize=14, fontweight="bold",
            transform=self.ax_sniper.transAxes)

        y = 0.90
        self.ax_sniper.text(
            0.04, y, "VIEW", color=_ACCENT, fontsize=9,
            fontweight="bold", transform=self.ax_sniper.transAxes)
        y -= 0.035
        for mode_label, mode_val in [("Single", False), ("Duplex 1+1", True)]:
            x = 0.04 + (0.0 if not mode_val else 0.25)
            active = self.duplex == mode_val
            col = _SNIPER_ACTIVE if active else _SNIPER_INACTIVE
            rect = FancyBboxPatch(
                (x, y - 0.01), 0.22, 0.030,
                boxstyle="round,pad=0.005",
                facecolor=col, edgecolor=_SNIPER_BORDER,
                transform=self.ax_sniper.transAxes,
                clip_on=False)
            self.ax_sniper.add_patch(rect)
            self.ax_sniper.text(
                x + 0.11, y + 0.005, mode_label,
                ha="center", va="center",
                color=_FG if active else _TEXT, fontsize=7,
                fontweight="bold" if active else "normal",
                transform=self.ax_sniper.transAxes)
            self._sniper_rects.append(
                ("duplex_toggle", mode_val, x, y - 0.01, x + 0.22, y + 0.020))

        if self.duplex:
            x_pane_a = 0.55
            x_pane_b = 0.75
            for plabel, pval in [("Pane A", "A"), ("Pane B", "B")]:
                x = x_pane_a if pval == "A" else x_pane_b
                active = self.sniper_pane == pval
                col = _SNIPER_ACTIVE if active else _SNIPER_INACTIVE
                rect = FancyBboxPatch(
                    (x, y - 0.01), 0.18, 0.030,
                    boxstyle="round,pad=0.005",
                    facecolor=col, edgecolor=_SNIPER_BORDER,
                    transform=self.ax_sniper.transAxes,
                    clip_on=False)
                self.ax_sniper.add_patch(rect)
                self.ax_sniper.text(
                    x + 0.09, y + 0.005, plabel,
                    ha="center", va="center",
                    color=_FG if active else _TEXT, fontsize=7,
                    fontweight="bold" if active else "normal",
                    transform=self.ax_sniper.transAxes)
                self._sniper_rects.append(
                    ("pane", pval, x, y - 0.01, x + 0.18, y + 0.020))

        if self.duplex and self.sniper_pane == "B":
            active_event = self.event_b
            active_layer = self.layer_b
            active_month = self.month_b
            active_display = self.display_b
            active_bath = self.show_bath_b
            active_tl = self.show_tl_b
            active_detect = self.show_detect_b
        else:
            active_event = self.current_event
            active_layer = self.current_layer
            active_month = self.current_month
            active_display = self.display_mode
            active_bath = self.show_bath
            active_tl = self.show_tl
            active_detect = self.show_detect

        y -= 0.06
        self.ax_sniper.text(
            0.04, y, "EVENT", color=_ACCENT, fontsize=9,
            fontweight="bold", transform=self.ax_sniper.transAxes)
        y -= 0.04
        events = list(EventType)
        btn_w = 0.17
        for i, ev in enumerate(events):
            x = 0.04 + i * (btn_w + 0.02)
            active = ev == active_event
            col = _SNIPER_ACTIVE if active else _SNIPER_INACTIVE
            rect = FancyBboxPatch(
                (x, y - 0.01), btn_w, 0.035,
                boxstyle="round,pad=0.005",
                facecolor=col, edgecolor=_SNIPER_BORDER,
                transform=self.ax_sniper.transAxes,
                clip_on=False)
            self.ax_sniper.add_patch(rect)
            self.ax_sniper.text(
                x + btn_w / 2, y + 0.007, _EVENT_FULL[ev],
                ha="center", va="center",
                color=_FG if active else _TEXT, fontsize=7,
                fontweight="bold" if active else "normal",
                transform=self.ax_sniper.transAxes)
            self._sniper_rects.append(
                ("event", i, x, y - 0.01, x + btn_w, y + 0.025))

        y -= 0.08
        self.ax_sniper.text(
            0.04, y, "LAYER", color=_ACCENT, fontsize=9,
            fontweight="bold", transform=self.ax_sniper.transAxes)
        y -= 0.04
        for i, layer in enumerate(LayerConfig):
            x = 0.04 + i * 0.19
            active = layer == active_layer
            col = _SNIPER_ACTIVE if active else _SNIPER_INACTIVE
            rect = FancyBboxPatch(
                (x, y - 0.01), 0.17, 0.035,
                boxstyle="round,pad=0.005",
                facecolor=col, edgecolor=_SNIPER_BORDER,
                transform=self.ax_sniper.transAxes,
                clip_on=False)
            self.ax_sniper.add_patch(rect)
            layer_label = _LAYER_DESCRIPTIONS.get(layer, f"L{layer.value}")
            self.ax_sniper.text(
                x + 0.085, y + 0.007, f"L{layer.value} {layer_label}",
                ha="center", va="center",
                color=_FG if active else _TEXT, fontsize=6,
                fontweight="bold" if active else "normal",
                transform=self.ax_sniper.transAxes)
            self._sniper_rects.append(
                ("layer", i, x, y - 0.01, x + 0.17, y + 0.025))

        y -= 0.08
        self.ax_sniper.text(
            0.04, y, "MONTH", color=_ACCENT, fontsize=9,
            fontweight="bold", transform=self.ax_sniper.transAxes)
        y -= 0.04
        for i in range(12):
            row = i // 6
            col_idx = i % 6
            x = 0.04 + col_idx * 0.155
            yy = y - row * 0.05
            active = (i + 1) == active_month
            col = _SNIPER_ACTIVE if active else _SNIPER_INACTIVE
            rect = FancyBboxPatch(
                (x, yy - 0.01), 0.14, 0.035,
                boxstyle="round,pad=0.005",
                facecolor=col, edgecolor=_SNIPER_BORDER,
                transform=self.ax_sniper.transAxes,
                clip_on=False)
            self.ax_sniper.add_patch(rect)
            self.ax_sniper.text(
                x + 0.07, yy + 0.007, _MONTH_THREE[i],
                ha="center", va="center",
                color=_FG if active else _TEXT, fontsize=8,
                fontweight="bold" if active else "normal",
                transform=self.ax_sniper.transAxes)
            self._sniper_rects.append(
                ("month", i + 1, x, yy - 0.01, x + 0.14, yy + 0.025))

        y -= 0.14
        self.ax_sniper.text(
            0.04, y, "DISPLAY", color=_ACCENT, fontsize=9,
            fontweight="bold", transform=self.ax_sniper.transAxes)
        y -= 0.04
        display_labels = [
            ("TL", "Transmission Loss"),
            ("RL", "Received Level"),
            ("SNR", "Signal to Noise"),
        ]
        for i, (mode, full_label) in enumerate(display_labels):
            x = 0.04 + i * 0.31
            active = mode == active_display
            col = _SNIPER_ACTIVE if active else _SNIPER_INACTIVE
            rect = FancyBboxPatch(
                (x, y - 0.01), 0.29, 0.035,
                boxstyle="round,pad=0.005",
                facecolor=col, edgecolor=_SNIPER_BORDER,
                transform=self.ax_sniper.transAxes,
                clip_on=False)
            self.ax_sniper.add_patch(rect)
            self.ax_sniper.text(
                x + 0.145, y + 0.007, full_label,
                ha="center", va="center",
                color=_FG if active else _TEXT, fontsize=8,
                fontweight="bold" if active else "normal",
                transform=self.ax_sniper.transAxes)
            self._sniper_rects.append(
                ("display", mode, x, y - 0.01, x + 0.29, y + 0.025))

        y -= 0.08
        self.ax_sniper.text(
            0.04, y, "OVERLAYS", color=_ACCENT, fontsize=9,
            fontweight="bold", transform=self.ax_sniper.transAxes)
        y -= 0.04
        overlay_labels = [
            ("Bathymetry", "show_bath"),
            ("Field", "show_tl"),
            ("Detection Contour", "show_detect"),
        ]
        overlay_active = {
            "show_bath": active_bath,
            "show_tl": active_tl,
            "show_detect": active_detect,
        }
        for i, (label, attr) in enumerate(overlay_labels):
            x = 0.04 + i * 0.31
            active = overlay_active[attr]
            col = _SNIPER_ACTIVE if active else _SNIPER_INACTIVE
            rect = FancyBboxPatch(
                (x, y - 0.01), 0.29, 0.035,
                boxstyle="round,pad=0.005",
                facecolor=col, edgecolor=_SNIPER_BORDER,
                transform=self.ax_sniper.transAxes,
                clip_on=False)
            self.ax_sniper.add_patch(rect)
            self.ax_sniper.text(
                x + 0.145, y + 0.007, label,
                ha="center", va="center",
                color=_FG if active else _TEXT, fontsize=8,
                fontweight="bold" if active else "normal",
                transform=self.ax_sniper.transAxes)
            self._sniper_rects.append(
                ("overlay", attr, x, y - 0.01, x + 0.29, y + 0.025))

        y -= 0.10
        hotkeys = [
            "1-5: tabs    6/0: zoom    \u2190\u2191\u2192\u2193: bearing/event",
            "[]: month    b/t/d: overlays    C: duplex    Esc: config",
            "Space: play    ./,: step    S: save    Q: quit",
        ]
        self.ax_sniper.text(
            0.04, y, "HOTKEYS", color=_ACCENT, fontsize=9,
            fontweight="bold", transform=self.ax_sniper.transAxes)
        for i, line in enumerate(hotkeys):
            self.ax_sniper.text(
                0.04, y - 0.04 - i * 0.035, line,
                color=_FAINT, fontsize=7, family="monospace",
                transform=self.ax_sniper.transAxes)

        self.fig.canvas.draw_idle()

    def _toggle_sniper(self):
        if self.freq_select_visible:
            self.freq_select_visible = False
            self.ax_freq_overlay.set_visible(False)
            self.ax_freq_overlay.set_position([0, 0, 0, 0])
        self.sniper_visible = not self.sniper_visible
        if self.sniper_visible:
            self._refresh_sniper()
            self.ax_sniper_bg.set_position([0, 0, 1, 1])
            self.ax_sniper_bg.set_visible(True)
            self.ax_sniper_bg.patch.set_facecolor("black")
            self.ax_sniper_bg.patch.set_alpha(0.6)
            self.ax_sniper.set_position([0.20, 0.08, 0.60, 0.84])
            self.ax_sniper.set_visible(True)
        else:
            self.ax_sniper_bg.set_visible(False)
            self.ax_sniper_bg.set_position([0, 0, 0, 0])
            self.ax_sniper.set_visible(False)
            self.ax_sniper.set_position([0, 0, 0, 0])
            self._refresh_current_tab()
        self.fig.canvas.draw_idle()

    def _toggle_freq_select(self):
        self.freq_select_visible = not self.freq_select_visible
        if self.freq_select_visible:
            self._render_freq_overlay()
            self.ax_freq_overlay.set_visible(True)
        else:
            self.ax_freq_overlay.set_visible(False)
            self.ax_freq_overlay.set_position([0, 0, 0, 0])
        self.fig.canvas.draw_idle()

    def _render_freq_overlay(self):
        self.ax_freq_overlay.clear()
        self.ax_freq_overlay.set_facecolor(_SNIPER_BG)
        self.ax_freq_overlay.set_xticks([])
        self.ax_freq_overlay.set_yticks([])
        for spine in self.ax_freq_overlay.spines.values():
            spine.set_color(_SNIPER_BORDER)
            spine.set_linewidth(2)
        self.ax_freq_overlay.set_xlim(0, 1)
        self.ax_freq_overlay.set_ylim(0, 1)
        self.ax_freq_overlay.set_position([0.05, 0.04, 0.20, 0.16])
        self._freq_overlay_rects = []

        self.ax_freq_overlay.text(
            0.45, 0.92, "FREQUENCY SELECT",
            ha="center", va="top", color="#22d3ee",
            fontsize=9, fontweight="bold",
            transform=self.ax_freq_overlay.transAxes)
        self.ax_freq_overlay.text(
            0.95, 0.95, "X",
            ha="center", va="top", color=_SNIPER_CLOSE,
            fontsize=12, fontweight="bold",
            transform=self.ax_freq_overlay.transAxes)

        y = 0.72
        for variant_freq, variant_tag, variant_label in ICEBERG_ROLL_ALL_FREQS:
            active = (variant_tag == self.iceberg_freq_tag)
            col = _SNIPER_ACTIVE if active else _SNIPER_INACTIVE
            rect = FancyBboxPatch(
                (0.08, y - 0.01), 0.84, 0.18,
                boxstyle="round,pad=0.005",
                facecolor=col, edgecolor=_SNIPER_BORDER,
                transform=self.ax_freq_overlay.transAxes,
                clip_on=False)
            self.ax_freq_overlay.add_patch(rect)
            self.ax_freq_overlay.text(
                0.50, y + 0.08, variant_label,
                ha="center", va="center",
                color=_FG, fontsize=9, fontweight="bold",
                transform=self.ax_freq_overlay.transAxes)
            self._freq_overlay_rects.append(
                (variant_tag, variant_label, variant_freq,
                 0.08, y - 0.01, 0.92, y + 0.17))
            y -= 0.26

    def _on_freq_overlay_click(self, event):
        if not self.freq_select_visible:
            return False
        if event.inaxes != self.ax_freq_overlay:
            return False

        inv = self.ax_freq_overlay.transAxes.inverted()
        x, y = inv.transform((event.x, event.y))

        if 0.85 <= x <= 1.0 and 0.85 <= y <= 1.0:
            self._toggle_freq_select()
            return True

        for vtag, vlabel, vfreq, x0, y0, x1, y1 in self._freq_overlay_rects:
            if x0 <= x <= x1 and y0 <= y <= y1:
                self.iceberg_freq_tag = vtag
                self.iceberg_freq_label = vlabel
                self._toggle_freq_select()
                self._refresh_current_tab()
                return True

        return False

    def _toggle_duplex(self):
        self.duplex = not self.duplex
        if self.duplex:
            self.btn_duplex.label.set_text("1+1")
            self.event_b = self.current_event
            self.month_b = self.current_month
            self.display_b = self.display_mode
            self.show_bath_b = self.show_bath
            self.show_tl_b = self.show_tl
            self.show_detect_b = self.show_detect
            prev = self.current_layer.value
            self.layer_b = list(LayerConfig)[max(0, prev - 1)]
            self.sniper_pane = "A"
        else:
            self.btn_duplex.label.set_text("1")
            self.sniper_pane = "A"
        if self.current_tab == 0:
            self._show_tab(0)
        self.fig.canvas.draw_idle()

    def _on_sniper_click(self, event):
        if not self.sniper_visible:
            return False
        if event.inaxes == self.ax_sniper_bg and event.inaxes != self.ax_sniper:
            self._toggle_sniper()
            return True
        if event.inaxes != self.ax_sniper:
            return False

        inv = self.ax_sniper.transAxes.inverted()
        x, y = inv.transform((event.x, event.y))

        close_hit = (0.90 <= x <= 1.0 and 0.93 <= y <= 1.0)
        if close_hit:
            self._toggle_sniper()
            return True

        for kind, val, x0, y0, x1, y1 in self._sniper_rects:
            if x0 <= x <= x1 and y0 <= y <= y1:
                if kind == "pane":
                    self.sniper_pane = val
                elif kind == "duplex_toggle":
                    self._toggle_duplex()
                elif self.duplex and self.sniper_pane == "B":
                    if kind == "event":
                        self.event_b = list(EventType)[val]
                    elif kind == "layer":
                        self.layer_b = list(LayerConfig)[val]
                    elif kind == "month":
                        self.month_b = val
                    elif kind == "display":
                        self.display_b = val
                    elif kind == "overlay":
                        attr_b = val + "_b"
                        setattr(self, attr_b,
                                not getattr(self, attr_b))
                else:
                    if kind == "event":
                        self.current_event = list(EventType)[val]
                    elif kind == "layer":
                        self.current_layer = list(LayerConfig)[val]
                    elif kind == "month":
                        self.current_month = val
                    elif kind == "display":
                        self.display_mode = val
                    elif kind == "overlay":
                        setattr(self, val,
                                not getattr(self, val))
                self._refresh_sniper()
                return True
        return False

    def _show_tab(self, idx):
        self.current_tab = idx

        for i, (ax, btn) in enumerate(self.tab_buttons):
            ax.set_facecolor(_TAB_ON if i == idx else _TAB_OFF)
            btn.color = _TAB_ON if i == idx else _TAB_OFF

        plan_vis = idx == 0
        self.ax_map.set_visible(plan_vis)
        self.ax_cbar.set_visible(plan_vis)
        self.ax_info.set_visible(plan_vis and not self.duplex)
        self.ax_map_b.set_visible(plan_vis and self.duplex)
        self.ax_cbar_b.set_visible(plan_vis and self.duplex)

        for j, (ax, _) in enumerate(self.zoom_btns_a):
            ax.set_visible(plan_vis)
            if plan_vis:
                pos = (self._zoom_btn_a_duplex[j] if self.duplex
                       else self._zoom_btn_a_single[j])
                ax.set_position(pos)
            else:
                ax.set_position([0, 0, 0, 0])
        for j, (ax, _) in enumerate(self.zoom_btns_b):
            vis = plan_vis and self.duplex
            ax.set_visible(vis)
            ax.set_position(self._zoom_btn_b_pos[j] if vis else [0, 0, 0, 0])

        wg_vis = idx == 1
        self.ax_wg.set_visible(wg_vis)
        self.ax_wg_ssp.set_visible(wg_vis)
        self.ax_wg_cbar.set_visible(wg_vis)
        self.ax_wg_info.set_visible(wg_vis)
        for j, (ax, _) in enumerate(self.wg_bearing_btns):
            ax.set_visible(wg_vis)
            ax.set_position(
                self._wg_btn_positions[j] if wg_vis else [0, 0, 0, 0])

        tl_vis = idx == 2
        self.ax_tl_plan.set_visible(tl_vis)
        self.ax_tl_wg.set_visible(tl_vis)
        self.ax_tl_ctrl.set_visible(tl_vis)
        self.ax_tl_play.set_visible(tl_vis)
        self.ax_tl_play.set_position(
            self._tl_play_pos if tl_vis else [0, 0, 0, 0])
        self.ax_tl_step.set_visible(tl_vis)
        self.ax_tl_step.set_position(
            self._tl_step_pos if tl_vis else [0, 0, 0, 0])

        globe_vis = idx == 3
        self.ax_globe.set_visible(globe_vis)
        self.ax_globe_cbar.set_visible(globe_vis)
        self.ax_globe_info.set_visible(globe_vis)

        con_vis = idx == 4
        self.ax_console.set_visible(con_vis)
        for j, (ax, _) in enumerate(self.console_btns):
            ax.set_visible(con_vis)
            ax.set_position(
                self._console_btn_positions[j] if con_vis else [0, 0, 0, 0])

        self._refresh_current_tab()

    def _refresh_current_tab(self):
        is_iceberg = self.current_event == EventType.ICEBERG_ROLL
        self.ax_freq_select_btn.set_visible(is_iceberg)
        if not is_iceberg:
            self.iceberg_freq_tag = None
            self.iceberg_freq_label = "2.2 Hz"
            if self.freq_select_visible:
                self._toggle_freq_select()
        self._update_titles()
        if self.current_tab == 0:
            self._update_plan_view()
            if not self.duplex:
                self._update_info_strip()
        elif self.current_tab == 1:
            self._update_waveguide()
        elif self.current_tab == 2:
            self._update_timelapse_display()
        elif self.current_tab == 3:
            self._update_global()
        elif self.current_tab == 4:
            self._refresh_console_display()
        self.fig.canvas.draw_idle()

    def _update_titles(self):
        freq = EVENT_FREQUENCIES[self.current_event]
        if (self.current_event == EventType.ICEBERG_ROLL
                and self.iceberg_freq_tag is not None):
            for vf, vt, vl in ICEBERG_ROLL_ALL_FREQS:
                if vt == self.iceberg_freq_tag:
                    freq = vf
                    break
        sl = source_level(self.current_event, freq)
        wind = self._wind_for_month()
        nl = wenz_noise(freq, wind, self._ice_at_source(self.current_month))
        threshold = sl - nl

        freq_str = f"{freq:.1f}" if freq != int(freq) else f"{freq:.0f}"

        if self.duplex:
            self.title_text.set_text(
                "Elephant Island  Duplex Comparison")
            layer_a = _LAYER_DESCRIPTIONS.get(self.current_layer, "")
            layer_b = _LAYER_DESCRIPTIONS.get(self.layer_b, "")
            self.subtitle_text.set_text(
                f"A: {_event_label(self.current_event)} "
                f"L{self.current_layer.value} {self._month_str()}  "
                f"{self.display_mode}    "
                f"B: {_event_label(self.event_b)} "
                f"L{self.layer_b.value} "
                f"{MONTH_LABELS.get(self.month_b, '')}  "
                f"{self.display_b}")
        else:
            self.title_text.set_text(
                f"Elephant Island  {_event_label(self.current_event)}")
            layer_desc = _LAYER_DESCRIPTIONS.get(
                self.current_layer, "")
            self.subtitle_text.set_text(
                f"{freq_str} Hz  |  {self._month_str()}  |  "
                f"L{self.current_layer.value} {layer_desc}  |  "
                f"SL {sl:.0f}  NL {nl:.0f}  "
                f"\u0394detect {threshold:.0f} dB  |  {self.display_mode}")

    def _update_info_strip(self):
        self.ax_info.clear()
        self.ax_info.set_facecolor(_PANEL)
        self.ax_info.set_xticks([])
        self.ax_info.set_yticks([])
        for spine in self.ax_info.spines.values():
            spine.set_color(_SNIPER_BORDER)

        freq = EVENT_FREQUENCIES[self.current_event]
        sl = source_level(self.current_event, freq)
        wind = self._wind_for_month()
        nl = wenz_noise(freq, wind, self._ice_at_source(self.current_month))
        threshold = sl - nl

        y = 0.95
        step = 0.04

        self.ax_info.text(
            0.5, y, "CURRENT VIEW",
            ha="center", va="top", color=_ACCENT,
            fontsize=9, fontweight="bold",
            transform=self.ax_info.transAxes)

        y -= step * 2
        self.ax_info.text(
            0.08, y, "Event", color=_FAINT, fontsize=7,
            transform=self.ax_info.transAxes, va="top")
        y -= step
        self.ax_info.text(
            0.08, y, _event_label(self.current_event),
            color=_FG, fontsize=9, fontweight="bold",
            transform=self.ax_info.transAxes, va="top")

        y -= step * 1.5
        self.ax_info.text(
            0.08, y, "Layer", color=_FAINT, fontsize=7,
            transform=self.ax_info.transAxes, va="top")
        y -= step
        layer_desc = _LAYER_DESCRIPTIONS.get(
            self.current_layer, "")
        self.ax_info.text(
            0.08, y, f"L{self.current_layer.value} {layer_desc}",
            color=_FG, fontsize=8, fontweight="bold",
            transform=self.ax_info.transAxes, va="top")

        y -= step * 1.5
        self.ax_info.text(
            0.08, y, "Month", color=_FAINT, fontsize=7,
            transform=self.ax_info.transAxes, va="top")
        y -= step
        self.ax_info.text(
            0.08, y, self._month_str(),
            color=_FG, fontsize=9, fontweight="bold",
            transform=self.ax_info.transAxes, va="top")

        y -= step * 1.5
        self.ax_info.text(
            0.08, y, "Display", color=_FAINT, fontsize=7,
            transform=self.ax_info.transAxes, va="top")
        y -= step
        mode_names = {"TL": "Transmission Loss",
                      "RL": "Received Level",
                      "SNR": "Signal to Noise"}
        self.ax_info.text(
            0.08, y, mode_names.get(self.display_mode, self.display_mode),
            color=_FG, fontsize=9, fontweight="bold",
            transform=self.ax_info.transAxes, va="top")

        y -= step * 1.5
        self.ax_info.text(
            0.08, y, "Frequency", color=_FAINT, fontsize=7,
            transform=self.ax_info.transAxes, va="top")
        y -= step
        self.ax_info.text(
            0.08, y, f"{freq:.0f} Hz",
            color=_FG, fontsize=9, fontweight="bold",
            transform=self.ax_info.transAxes, va="top")

        y -= step * 2
        self.ax_info.text(
            0.5, y, "ACOUSTICS",
            ha="center", va="top", color=_ACCENT,
            fontsize=9, fontweight="bold",
            transform=self.ax_info.transAxes)

        y -= step * 1.5
        self.ax_info.text(
            0.08, y, f"SL  {sl:.0f} dB",
            color=_FG, fontsize=8,
            transform=self.ax_info.transAxes, va="top")
        y -= step
        self.ax_info.text(
            0.08, y, f"NL  {nl:.0f} dB",
            color=_FG, fontsize=8,
            transform=self.ax_info.transAxes, va="top")
        y -= step
        self.ax_info.text(
            0.08, y, f"\u0394detect  {threshold:.0f} dB",
            color=_FG, fontsize=8,
            transform=self.ax_info.transAxes, va="top")
        y -= step
        self.ax_info.text(
            0.08, y, f"Wind  {wind:.1f} m/s",
            color=_FG, fontsize=8,
            transform=self.ax_info.transAxes, va="top")

    def _tag(self):
        base = self.current_event.value
        if (self.current_event == EventType.ICEBERG_ROLL
                and self.iceberg_freq_tag is not None):
            base = f"{base}_{self.iceberg_freq_tag}"
        return (f"{base}"
                f"_m{self.current_month:02d}"
                f"_L{self.current_layer.value}")

    def _make_tag(self, event, month, layer, freq_tag=None):
        base = event.value
        if (event == EventType.ICEBERG_ROLL
                and freq_tag is not None):
            base = f"{base}_{freq_tag}"
        return (f"{base}"
                f"_m{month:02d}"
                f"_L{layer.value}")

    def _month_str(self):
        return MONTH_LABELS.get(self.current_month, "")

    def _wind_for(self, month):
        mw = self.index.get("monthly_wind")
        if mw is None:
            return 10.0
        key = str(month)
        if key not in mw:
            return 10.0
        return mw[key]

    def _convert_field_for(self, tl_polar, event, month, display_mode):
        freq = EVENT_FREQUENCIES[event]
        if display_mode == "TL":
            return tl_polar
        sl = source_level(event, freq)
        rl = sl - tl_polar
        if display_mode == "RL":
            return rl
        wind = self._wind_for(month)
        nl_arr = self._bearing_nl_array(freq, wind, month)
        return rl - nl_arr[np.newaxis, :]

    def _display_range_for(self, display_mode):
        if display_mode == "TL":
            return 60, 200, _tl_cmap(), "TL (dB)"
        elif display_mode == "RL":
            return -20, 80, _tl_cmap(), "RL (dB)"
        else:
            return -40, 40, _snr_cmap(), "SNR (dB)"

    def _contour_level_for(self, event, month, display_mode):
        freq = EVENT_FREQUENCIES[event]
        sl = source_level(event, freq)
        wind = self._wind_for(month)
        nl = wenz_noise(freq, wind, self._ice_at_source(self.current_month))
        if display_mode == "TL":
            return sl - nl
        elif display_mode == "RL":
            return nl
        else:
            return 0.0

    def _convert_field(self, tl_polar):
        freq = EVENT_FREQUENCIES[self.current_event]
        if self.display_mode == "TL":
            return tl_polar
        sl = source_level(self.current_event, freq)
        rl = sl - tl_polar
        if self.display_mode == "RL":
            return rl
        wind = self._wind_for_month()
        is_waveguide = tl_polar.ndim == 2 and tl_polar.shape[1] != N_THETA
        if is_waveguide:
            ice_c = self._ice_at_bearing(
                self.current_bearing, 100000.0, self.current_month)
            nl = wenz_noise(freq, wind, ice_c)
            return rl - nl
        nl_arr = self._bearing_nl_array(freq, wind, self.current_month)
        return rl - nl_arr[np.newaxis, :]

    def _display_range(self):
        if self.display_mode == "TL":
            return 60, 200, _tl_cmap(), "TL (dB)"
        elif self.display_mode == "RL":
            return -20, 80, _tl_cmap(), "RL (dB)"
        else:
            return -40, 40, _snr_cmap(), "SNR (dB)"

    def _detection_contour_level(self):
        freq = EVENT_FREQUENCIES[self.current_event]
        sl = source_level(self.current_event, freq)
        wind = self._wind_for_month()
        nl = wenz_noise(freq, wind, self._ice_at_source(self.current_month))
        if self.display_mode == "TL":
            return sl - nl
        elif self.display_mode == "RL":
            return nl
        else:
            return 0.0

    def _zoom_extent(self, zoom_km):
        lat_deg_per_km = 1.0 / 111.0
        lon_deg_per_km = 1.0 / (111.0 * np.cos(np.radians(CALVING_LAT)))
        dlat = zoom_km * lat_deg_per_km
        dlon = zoom_km * lon_deg_per_km
        return (CALVING_LON - dlon, CALVING_LON + dlon,
                CALVING_LAT - dlat, CALVING_LAT + dlat)

    def _set_zoom_a(self, km):
        self.current_zoom = km
        self._refresh_current_tab()

    def _set_zoom_b(self, km):
        self.zoom_b = km
        self._refresh_current_tab()

    def _update_plan_view(self):
        if self.duplex:
            self.ax_map.set_position([0.03, 0.04, 0.44, 0.90])
            self.ax_cbar.set_position([0.47, 0.12, 0.008, 0.58])
            self.ax_map_b.set_position([0.52, 0.04, 0.44, 0.90])
            self.ax_cbar_b.set_position([0.96, 0.12, 0.008, 0.58])

            self._render_map_pane(
                self.ax_map, self.ax_cbar,
                self.current_event, self.current_month,
                self.current_layer, self.display_mode,
                self.show_bath, self.show_tl, self.show_detect,
                label="A", zoom_km=self.current_zoom,
                freq_tag=self.iceberg_freq_tag)
            self._render_map_pane(
                self.ax_map_b, self.ax_cbar_b,
                self.event_b, self.month_b,
                self.layer_b, self.display_b,
                self.show_bath_b, self.show_tl_b, self.show_detect_b,
                label="B", zoom_km=self.zoom_b)
        else:
            self.ax_map.set_position([0.06, 0.04, 0.68, 0.90])
            self.ax_cbar.set_position([0.75, 0.12, 0.012, 0.58])

            self._render_map_pane(
                self.ax_map, self.ax_cbar,
                self.current_event, self.current_month,
                self.current_layer, self.display_mode,
                self.show_bath, self.show_tl, self.show_detect,
                zoom_km=self.current_zoom,
                freq_tag=self.iceberg_freq_tag)

    def _render_map_pane(self, ax, cbar_ax, event, month, layer,
                         display_mode, show_bath, show_tl, show_detect,
                         label=None, zoom_km=200, freq_tag=None):
        ax.clear()
        ax.set_facecolor(_BG)

        extent = [self.lons[0], self.lons[-1],
                  self.lats[0], self.lats[-1]]

        ax.set_aspect("auto")

        if show_bath:
            ocean = np.where(self.elevation < 0, self.depths, np.nan)
            ax.imshow(
                ocean, origin="lower", extent=extent,
                cmap=_bath_cmap(), vmin=0, vmax=5500,
                interpolation="bilinear", zorder=1)

            try:
                ax.contour(
                    self.lon_2d, self.lat_2d, self.depths,
                    levels=_ISOBATH_DEPTHS,
                    colors=["#64748b"],
                    linewidths=0.6, alpha=0.5, zorder=3)
            except Exception:
                pass

        tl_geo = None
        if show_tl:
            tag = self._make_tag(event, month, layer, freq_tag=freq_tag)
            pv_path = LAYERS_DIR / f"planview_{tag}.npz"
            if pv_path.exists():
                data = np.load(str(pv_path))
                tl = data["tl"]
                ranges = data["ranges"]
                field = self._convert_field_for(tl, event, month, display_mode)
                tl_geo = self._polar_to_geographic(field, ranges)
                vmin, vmax, cmap, clabel = self._display_range_for(display_mode)
                ax.imshow(
                    tl_geo, origin="lower", extent=extent,
                    cmap=cmap, vmin=vmin, vmax=vmax,
                    interpolation="bilinear",
                    alpha=0.7, zorder=10)

                cbar_ax.clear()
                cbar_ax.set_visible(True)
                sm = plt.cm.ScalarMappable(
                    cmap=cmap,
                    norm=plt.Normalize(vmin=vmin, vmax=vmax))
                sm.set_array([])
                cb = self.fig.colorbar(sm, cax=cbar_ax)
                cb.set_label(clabel, color=_TEXT, fontsize=7)
                cb.ax.tick_params(colors=_TEXT, labelsize=6)
            else:
                cbar_ax.set_visible(False)
        else:
            cbar_ax.set_visible(False)

        land = np.where(self.elevation >= 0, self.elevation, np.nan)
        ax.imshow(
            land, origin="lower", extent=extent,
            cmap=_land_cmap(), vmin=0, vmax=500,
            interpolation="bilinear", zorder=12)

        try:
            ax.contour(
                self.lon_2d, self.lat_2d, self.elevation,
                levels=[0], colors=["#ffffff"],
                linewidths=1.2, zorder=13)
        except Exception:
            pass

        ax.plot(
            CALVING_LON, CALVING_LAT, "*",
            color=_SOURCE, markersize=12, zorder=20)

        for rng, col, lbl in zip(
                DETECTOR_RANGES_M, _DETECTOR_VIS, DETECTOR_LABELS):
            dlat, dlon = haversine_forward(
                CALVING_LAT, CALVING_LON, 0.0, rng)
            ax.plot(
                dlon, dlat, "o", color=col,
                markersize=5, zorder=20)
            ax.annotate(
                f"{lbl} {rng/1000:.0f} km", (dlon, dlat),
                textcoords="offset points", xytext=(8, 4),
                fontsize=7, color=col, zorder=21)

        if show_detect and tl_geo is not None:
            level = self._contour_level_for(event, month, display_mode)
            try:
                cs = ax.contour(
                    self.lon_2d, self.lat_2d, tl_geo,
                    levels=[level], colors=[_DETECT],
                    linewidths=1.5, zorder=15)
                ax.clabel(
                    cs, inline=True, fontsize=7,
                    fmt=f"{level:.0f} dB")
            except Exception:
                pass

        ax.tick_params(colors=_TEXT, labelsize=7)

        if label:
            layer_desc = _LAYER_DESCRIPTIONS.get(layer, "")
            freq = EVENT_FREQUENCIES[event]
            pane_title = (f"{label}  {_event_label(event)}  "
                          f"{freq:.0f} Hz  {MONTH_LABELS.get(month, '')}  "
                          f"L{layer.value} {layer_desc}  {display_mode}")
            colour = _ACCENT if label == "A" else "#06b6d4"
            ax.set_title(pane_title, color=colour, fontsize=8, pad=4)
        else:
            ax.set_xlabel("Longitude (\u00b0)", color=_TEXT, fontsize=9)
            ax.set_ylabel("Latitude (\u00b0)", color=_TEXT, fontsize=9)

        zlon_min, zlon_max, zlat_min, zlat_max = self._zoom_extent(zoom_km)
        ax.set_xlim(max(zlon_min, self.lons[0]), min(zlon_max, self.lons[-1]))
        ax.set_ylim(max(zlat_min, self.lats[0]), min(zlat_max, self.lats[-1]))

    def _polar_to_geographic(self, field_polar, ranges_m):
        dist = self._geo_dist_flat
        itheta = self._geo_itheta_flat
        nr_out = field_polar.shape[0]

        ir = np.searchsorted(ranges_m, dist) - 1
        ir = np.clip(ir, 0, nr_out - 2)

        dr = np.maximum(ranges_m[ir + 1] - ranges_m[ir], 1.0)
        frac = np.clip((dist - ranges_m[ir]) / dr, 0.0, 1.0)

        val = (field_polar[ir, itheta] * (1.0 - frac)
               + field_polar[ir + 1, itheta] * frac)

        mask = (dist > ranges_m[-1]) | (dist < ranges_m[0])
        val[mask] = np.nan

        return val.reshape(self._geo_shape)

    def _ortho_inverse(self, x_grid, y_grid):
        rho = np.sqrt(x_grid ** 2 + y_grid ** 2)
        valid = rho <= 1.0
        c = np.arcsin(np.clip(rho, 0, 1))
        lat0_r = np.radians(CALVING_LAT)
        lon0_r = np.radians(CALVING_LON)
        safe_rho = np.where(rho > 1e-10, rho, 1.0)
        lat = np.arcsin(
            np.cos(c) * np.sin(lat0_r)
            + y_grid * np.sin(c) * np.cos(lat0_r) / safe_rho)
        lon = lon0_r + np.arctan2(
            x_grid * np.sin(c),
            safe_rho * np.cos(lat0_r) * np.cos(c)
            - y_grid * np.sin(lat0_r) * np.sin(c))
        return np.degrees(lat), np.degrees(lon), valid

    def _ortho_forward(self, lats, lons):
        lat_r = np.radians(np.asarray(lats))
        lon_r = np.radians(np.asarray(lons))
        lat0_r = np.radians(CALVING_LAT)
        lon0_r = np.radians(CALVING_LON)
        cos_c = (np.sin(lat0_r) * np.sin(lat_r)
                 + np.cos(lat0_r) * np.cos(lat_r) * np.cos(lon_r - lon0_r))
        x = np.cos(lat_r) * np.sin(lon_r - lon0_r)
        y = (np.cos(lat0_r) * np.sin(lat_r)
             - np.sin(lat0_r) * np.cos(lat_r) * np.cos(lon_r - lon0_r))
        visible = cos_c > 0
        return x, y, visible

    def _load_global_data(self):
        tag = f"{self.current_event.value}_m{self.current_month:02d}"
        key = f"gl_{tag}"
        if key not in self._globe_cache:
            path = GLOBAL_DIR / f"global_{tag}.npz"
            if path.exists():
                d = np.load(str(path))
                self._globe_cache[key] = {
                    "tl": d["tl"], "ranges": d["ranges"],
                    "boundary_tl": d["boundary_tl"],
                    "boundary_range": float(d["boundary_range"]),
                }
            else:
                self._globe_cache[key] = None
        return self._globe_cache[key]

    def _load_global_depths(self):
        key = "gl_depths"
        if key not in self._globe_cache:
            path = GLOBAL_DIR / "global_depths.npz"
            if path.exists():
                d = np.load(str(path))
                self._globe_cache[key] = {
                    "ranges": d["ranges"].astype(np.float64),
                    "depths": d["depths"],
                }
            else:
                self._globe_cache[key] = None
        return self._globe_cache[key]

    def _update_global(self):
        self.ax_globe.clear()
        self.ax_globe.set_facecolor(_BG)
        self.ax_globe.set_xticks([])
        self.ax_globe.set_yticks([])

        gl_data = self._load_global_data()
        tag = self._tag()
        pv_path = LAYERS_DIR / f"planview_{tag}.npz"
        pv_data = None
        if pv_path.exists():
            d = np.load(str(pv_path))
            pv_data = {"tl": d["tl"], "ranges": d["ranges"]}

        if gl_data is None and pv_data is None:
            self.ax_globe.text(
                0.5, 0.5, "No global data\nRun --precompute Phase 4",
                ha="center", va="center", color=_FAINT,
                fontsize=12, transform=self.ax_globe.transAxes)
            self.ax_globe_cbar.set_visible(False)
            self._update_global_info(None, None)
            return

        n_pix = 500
        x_1d = np.linspace(-1.0, 1.0, n_pix)
        y_1d = np.linspace(-1.0, 1.0, n_pix)
        x_grid, y_grid = np.meshgrid(x_1d, y_1d)

        lats, lons, valid = self._ortho_inverse(x_grid, y_grid)

        lat0_r = np.radians(CALVING_LAT)
        lat_r = np.radians(lats)
        dlon = np.radians(lons - CALVING_LON)
        x_b = np.sin(dlon) * np.cos(lat_r)
        y_b = (np.cos(lat0_r) * np.sin(lat_r)
               - np.sin(lat0_r) * np.cos(lat_r) * np.cos(dlon))
        bearings = np.degrees(np.arctan2(x_b, y_b)) % 360.0

        dlat_r = np.radians(lats - CALVING_LAT)
        a = (np.sin(dlat_r / 2) ** 2
             + np.cos(lat0_r) * np.cos(lat_r) * np.sin(dlon / 2) ** 2)
        ranges = R_EARTH * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

        ocean_base = np.array([0.02, 0.08, 0.18, 1.0])
        land_rgba = np.array([0.55, 0.45, 0.33, 1.0])
        bg_rgba = np.array([0.04, 0.055, 0.1, 1.0])

        gl_depths = self._load_global_depths()
        is_land = np.zeros((n_pix, n_pix), dtype=bool)

        if gl_depths is not None:
            depth_ranges = gl_depths["ranges"]
            depth_arr = gl_depths["depths"]
            theta_1d_d = np.arange(361, dtype=np.float64)
            depth_padded = np.concatenate(
                [depth_arr, depth_arr[:, 0:1]], axis=1).astype(np.float64)
            depth_interp = RegularGridInterpolator(
                (depth_ranges, theta_1d_d), depth_padded,
                method="nearest", bounds_error=False, fill_value=0.0)
            pts_d = np.stack([ranges.ravel(), bearings.ravel()], axis=-1)
            interp_depth = depth_interp(pts_d).reshape(n_pix, n_pix)
            is_land = valid & (interp_depth < 1.0) & (ranges > 500.0)

        boundary_range = 0.0
        combined_tl = np.full((n_pix, n_pix), GLOBAL_LAND_TL, dtype=np.float64)

        if pv_data is not None:
            pv_ranges = pv_data["ranges"].astype(np.float64)
            pv_tl = pv_data["tl"].astype(np.float64)
            boundary_range = float(pv_ranges[-1])
            theta_1d_pv = np.arange(361, dtype=np.float64)
            pv_padded = np.concatenate([pv_tl, pv_tl[:, 0:1]], axis=1)
            pv_interp = RegularGridInterpolator(
                (pv_ranges, theta_1d_pv), pv_padded,
                method="linear", bounds_error=False, fill_value=np.nan)
            pts_pv = np.stack([ranges.ravel(), bearings.ravel()], axis=-1)
            local_tl = pv_interp(pts_pv).reshape(n_pix, n_pix)
            local_mask = valid & (ranges <= boundary_range) & np.isfinite(local_tl)
            combined_tl[local_mask] = local_tl[local_mask]

        if gl_data is not None:
            gl_ranges = gl_data["ranges"].astype(np.float64)
            gl_tl = gl_data["tl"].astype(np.float64)
            theta_1d_gl = np.arange(361, dtype=np.float64)
            gl_padded = np.concatenate([gl_tl, gl_tl[:, 0:1]], axis=1)
            gl_interp = RegularGridInterpolator(
                (gl_ranges, theta_1d_gl), gl_padded,
                method="linear", bounds_error=False, fill_value=np.nan)
            pts_gl = np.stack([ranges.ravel(), bearings.ravel()], axis=-1)
            global_tl = gl_interp(pts_gl).reshape(n_pix, n_pix)
            global_mask = (valid & (ranges > boundary_range)
                           & np.isfinite(global_tl))
            combined_tl[global_mask] = global_tl[global_mask]

        display = self._convert_field(combined_tl)
        vmin, vmax, cmap, clabel = self._display_range()
        norm = plt.Normalize(vmin=vmin, vmax=vmax)

        has_data = valid & (combined_tl < GLOBAL_LAND_TL - 1)
        normalised = norm(display)
        colours = cmap(normalised)

        image = np.full((n_pix, n_pix, 4), 0.0, dtype=np.float64)
        for c in range(4):
            image[:, :, c] = np.where(valid, ocean_base[c], bg_rgba[c])
        for c in range(4):
            image[:, :, c] = np.where(is_land, land_rgba[c], image[:, :, c])

        alpha_tl = 0.75
        for c in range(3):
            image[:, :, c] = np.where(
                has_data & ~is_land,
                colours[:, :, c] * alpha_tl + image[:, :, c] * (1 - alpha_tl),
                image[:, :, c])

        image = np.clip(image, 0, 1)
        self.ax_globe.imshow(
            image, extent=[-1, 1, -1, 1], origin="lower", aspect="equal")

        if boundary_range > 0:
            theta_ring = np.linspace(0, 2 * np.pi, 361)
            delta = boundary_range / R_EARTH
            ring_lats = np.degrees(
                np.arcsin(np.sin(lat0_r) * np.cos(delta)
                          + np.cos(lat0_r) * np.sin(delta) * np.cos(theta_ring)))
            ring_lons = CALVING_LON + np.degrees(
                np.arctan2(np.sin(theta_ring) * np.sin(delta) * np.cos(lat0_r),
                           np.cos(delta) - np.sin(lat0_r)
                           * np.sin(np.radians(ring_lats))))
            rx, ry, rv = self._ortho_forward(ring_lats, ring_lons)
            rx_vis = np.where(rv, rx, np.nan)
            ry_vis = np.where(rv, ry, np.nan)
            self.ax_globe.plot(
                rx_vis, ry_vis, color=_ACCENT, linewidth=1.0,
                linestyle="--", alpha=0.8, zorder=5)

        circle = plt.Circle(
            (0, 0), 1.0, fill=False, edgecolor=_FAINT,
            linewidth=1.0, zorder=10)
        self.ax_globe.add_patch(circle)

        sx, sy, sv = self._ortho_forward(CALVING_LAT, CALVING_LON)
        if sv:
            self.ax_globe.plot(
                sx, sy, "*", color=_SOURCE, markersize=12,
                markeredgecolor="black", markeredgewidth=0.5, zorder=15)

        self.ax_globe.set_xlim(-1.05, 1.05)
        self.ax_globe.set_ylim(-1.05, 1.05)
        for spine in self.ax_globe.spines.values():
            spine.set_visible(False)

        self.ax_globe_cbar.clear()
        self.ax_globe_cbar.set_visible(True)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cb = self.fig.colorbar(sm, cax=self.ax_globe_cbar)
        cb.set_label(clabel, color=_TEXT, fontsize=7)
        cb.ax.tick_params(colors=_TEXT, labelsize=6)

        self._update_global_info(gl_data, pv_data)

    def _update_global_info(self, gl_data, pv_data):
        self.ax_globe_info.clear()
        self.ax_globe_info.set_facecolor(_PANEL)
        self.ax_globe_info.set_xticks([])
        self.ax_globe_info.set_yticks([])
        for spine in self.ax_globe_info.spines.values():
            spine.set_color(_SNIPER_BORDER)

        freq = EVENT_FREQUENCIES[self.current_event]
        sl = source_level(self.current_event, freq)
        wind = self._wind_for_month()
        nl = wenz_noise(freq, wind, self._ice_at_source(self.current_month))

        y = 0.95
        step = 0.04

        self.ax_globe_info.text(
            0.5, y, "GLOBAL VIEW",
            ha="center", va="top", color=_ACCENT,
            fontsize=9, fontweight="bold",
            transform=self.ax_globe_info.transAxes)

        y -= step * 2
        lines = [
            f"Event:   {_event_label(self.current_event)}",
            f"Freq:    {freq:.1f} Hz",
            f"Month:   {self._month_str()}",
            f"Layer:   L{self.current_layer.value}",
            "",
            f"SL:      {sl:.1f} dB",
            f"NL:      {nl:.1f} dB",
            f"Detect:  {sl - nl:.0f} dB TL",
            "",
            "COVERAGE",
        ]

        if pv_data is not None:
            br = float(pv_data["ranges"][-1]) / 1000.0
            lines.append(f"  PE:    0-{br:.0f} km")
        else:
            lines.append("  PE:    not available")

        if gl_data is not None:
            gr_max = float(gl_data["ranges"][-1]) / 1000.0
            br = float(gl_data["boundary_range"]) / 1000.0
            lines.append(f"  Extrap: {br:.0f}-{gr_max:.0f} km")
        else:
            lines.append("  Extrap: not available")

        lines.append("")
        lines.append("PHYSICS")
        lines.append("  Inner ring: full 3D PE")
        lines.append("  Outer: cylindrical + Ainslie")
        lines.append("  Land: GEBCO depth = 0 m")
        lines.append("  Shoal: mode strip 3 dB/km")
        lines.append("")
        lines.append("--- dashed = PE boundary ---")

        for i, line in enumerate(lines):
            self.ax_globe_info.text(
                0.05, y - i * step, line,
                color=_FG, fontsize=7, family="monospace",
                transform=self.ax_globe_info.transAxes,
                va="top")

    def _set_bearing(self, bearing):
        wg = WAVEGUIDE_BEARINGS
        nearest = min(wg, key=lambda b: abs(b - bearing))
        self.current_bearing = nearest
        if self.current_tab == 1:
            self._refresh_current_tab()

    def _update_waveguide(self):
        self.ax_wg.clear()
        self.ax_wg.set_facecolor(_BG)
        self.ax_wg.invert_yaxis()

        tag = self._tag()
        bearing = self.current_bearing
        wg_path = LAYERS_DIR / f"waveguide_{tag}_{bearing:03d}deg.npz"
        if not wg_path.exists():
            self.ax_wg.text(
                0.5, 0.5, "No waveguide data",
                ha="center", va="center", color=_FAINT,
                fontsize=12, transform=self.ax_wg.transAxes)
            self.fig.canvas.draw_idle()
            return

        data = np.load(str(wg_path))
        tl_wg = data["tl"]
        ranges = data["ranges"]
        depth_grid = data["depth_grid"]
        ranges_km = ranges / 1000.0

        field = self._convert_field(tl_wg)
        vmin, vmax, cmap, clabel = self._display_range()

        bath = None
        if self.gebco is not None:
            bath = extract_transect(
                self.gebco, CALVING_LAT, CALVING_LON,
                bearing, max_range_km=EVENT_MAX_RANGES[self.current_event] / 1000.0)

        max_depth = float(depth_grid[-1])
        if bath is not None:
            max_depth = min(max_depth, float(np.max(bath.depths)) * 1.2)
        max_depth = max(max_depth, 500.0)

        self.ax_wg.pcolormesh(
            ranges_km, depth_grid, field.T,
            cmap=cmap, vmin=vmin, vmax=vmax,
            shading="auto")

        if bath is not None:
            self.ax_wg.fill_between(
                bath.ranges / 1000.0, bath.depths,
                max_depth, color=_SEABED, alpha=0.8, zorder=5)
            self.ax_wg.plot(
                bath.ranges / 1000.0, bath.depths,
                color="#5a4a3a", linewidth=1.5, zorder=6)

        self.ax_wg.set_ylim(max_depth, 0)

        for rng, col, lbl in zip(
                DETECTOR_RANGES_M, _DETECTOR_VIS, DETECTOR_LABELS):
            rng_km = rng / 1000.0
            if rng_km <= ranges_km[-1]:
                self.ax_wg.axvline(
                    rng_km, color=col, linestyle="--",
                    linewidth=0.8, alpha=0.6)
                self.ax_wg.text(
                    rng_km, 10, lbl, color=col,
                    fontsize=7, ha="center")

        self.ax_wg.axhline(
            RECEIVER_DEPTH, color=_ACCENT,
            linestyle=":", linewidth=0.8, alpha=0.5)

        self.ax_wg.set_xlabel("Range (km)", color=_TEXT, fontsize=9)
        self.ax_wg.set_ylabel("Depth (m)", color=_TEXT, fontsize=9)
        self.ax_wg.tick_params(colors=_TEXT, labelsize=7)

        land_flag = bearing in self.land_bearings
        self.ax_wg.set_title(
            f"{bearing:03d}\u00b0 {'  LAND' if land_flag else ''}",
            color=_FG, fontsize=10)

        self.ax_wg_cbar.clear()
        sm = plt.cm.ScalarMappable(
            cmap=cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
        sm.set_array([])
        cb = self.fig.colorbar(sm, cax=self.ax_wg_cbar)
        cb.set_label(clabel, color=_TEXT, fontsize=9)
        cb.ax.tick_params(colors=_TEXT, labelsize=7)

        self._draw_ssp(bearing)
        self._update_wg_info(tl_wg, ranges, depth_grid, bearing)

    def _draw_ssp(self, bearing):
        self.ax_wg_ssp.clear()
        self.ax_wg_ssp.set_facecolor(_BG)
        depths, speeds, channel = _antarctic_ssp()
        self.ax_wg_ssp.plot(speeds, depths, color=_ACCENT, linewidth=1.5)
        self.ax_wg_ssp.axhline(
            channel, color=_SOURCE, linestyle="--",
            linewidth=0.8, alpha=0.7)
        self.ax_wg_ssp.text(
            speeds[0], channel, f" {channel:.0f} m",
            color=_SOURCE, fontsize=7, va="bottom")
        self.ax_wg_ssp.invert_yaxis()
        self.ax_wg_ssp.set_xlabel("c (m/s)", color=_TEXT, fontsize=7)
        self.ax_wg_ssp.set_ylabel("Depth (m)", color=_TEXT, fontsize=7)
        self.ax_wg_ssp.tick_params(colors=_TEXT, labelsize=6)
        self.ax_wg_ssp.set_title(
            f"SSP {bearing}\u00b0", color=_TEXT, fontsize=8)

    def _update_wg_info(self, tl_arr, ranges, depth_grid, bearing):
        self.ax_wg_info.clear()
        self.ax_wg_info.set_facecolor(_PANEL)
        self.ax_wg_info.set_xticks([])
        self.ax_wg_info.set_yticks([])
        for spine in self.ax_wg_info.spines.values():
            spine.set_color(_FAINT)

        freq = EVENT_FREQUENCIES[self.current_event]
        sl = source_level(self.current_event, freq)
        wind = self._wind_for_month()

        lines = [
            f"Event:   {_event_label(self.current_event)}",
            f"Freq:    {freq:.1f} Hz",
            f"SL:      {sl:.1f} dB",
            f"Month:   {self._month_str()}",
            f"Bearing: {bearing}\u00b0",
            "",
        ]

        itheta = bearing % N_THETA
        for rng, col, lbl in zip(
                DETECTOR_RANGES_M, _DETECTOR_VIS, DETECTOR_LABELS):
            ir = np.argmin(np.abs(ranges - rng))
            tl_val = float(tl_arr[ir, itheta]) if itheta < tl_arr.shape[1] else 300.0
            rl_val = sl - tl_val
            ice_c = self._ice_at_bearing(
                bearing, rng, self.current_month)
            nl_det = wenz_noise(freq, wind, ice_c)
            snr_val = rl_val - nl_det
            detected = "DETECTED" if snr_val > 0 else "NOT DETECTED"
            lines.append(f"Det {lbl} ({rng/1000:.0f} km)  NL={nl_det:.1f}")
            lines.append(f"  TL={tl_val:.1f}  RL={rl_val:.1f}"
                         f"  SNR={snr_val:.1f}  {detected}")
            lines.append("")

        if bearing in self.land_bearings:
            lines.append("LAND OBSTRUCTION")

        for i, line in enumerate(lines):
            self.ax_wg_info.text(
                0.05, 0.95 - i * 0.055, line,
                color=_FG, fontsize=7, family="monospace",
                transform=self.ax_wg_info.transAxes,
                va="top")

    def _update_timelapse_display(self):
        self.ax_tl_plan.clear()
        self.ax_tl_plan.set_facecolor(_BG)
        self.ax_tl_wg.clear()
        self.ax_tl_wg.set_facecolor(_BG)
        self.ax_tl_wg.invert_yaxis()

        max_range = EVENT_MAX_RANGES[self.current_event]
        max_time = max_range / SOUND_SPEED_REF
        t = self.timelapse_frame * max_time / 100.0
        front_range = t * SOUND_SPEED_REF

        n_freqs = self.index.get("n_timelapse_freqs", 3)
        fields = []
        freqs = []
        common_ranges = None

        for fi in range(n_freqs):
            tag = f"{self.current_event.value}_m{self.current_month:02d}_f{fi}"
            pv_path = TIMELAPSE_DIR / f"planview_{tag}.npz"
            if not pv_path.exists():
                break
            d = np.load(str(pv_path))
            fields.append(d["complex_field"])
            freqs.append(float(d["freq"]))
            r = d["ranges"]
            if common_ranges is None or len(r) < len(common_ranges):
                common_ranges = r

        use_pulse = len(fields) > 0 and common_ranges is not None

        if use_pulse:
            nr_common = len(common_ranges)
            pulse = np.zeros((nr_common, fields[0].shape[1]),
                             dtype=np.float64)
            for fi in range(len(fields)):
                f_field = fields[fi]
                if f_field.shape[0] != nr_common:
                    f_field = f_field[:nr_common]
                omega = 2.0 * np.pi * freqs[fi]
                pulse += np.real(
                    f_field * np.exp(-1j * omega * t))

            intensity = np.abs(pulse) ** 2
            with np.errstate(divide="ignore", invalid="ignore"):
                tl = np.where(
                    intensity > 1e-30,
                    -10.0 * np.log10(np.maximum(intensity, 1e-300)),
                    300.0)

            mask = common_ranges <= front_range
            tl[~mask] = np.nan

            tl_geo = self._polar_to_geographic(tl, common_ranges)
        else:
            self.ax_tl_plan.text(
                0.5, 0.5, "No timelapse data\nRun --precompute",
                ha="center", va="center", color=_FAINT,
                fontsize=12, transform=self.ax_tl_plan.transAxes)
            self.tl_clock_text.set_text("")
            self.tl_event_text.set_text("")
            self.ax_tl_plan.set_title(
                "Plan View Timelapse", color=_FG, fontsize=10)
            self.ax_tl_wg.set_title(
                "Waveguide 000\u00b0 Timelapse", color=_FG, fontsize=10)
            self.fig.canvas.draw_idle()
            return

        extent = [self.lons[0], self.lons[-1],
                  self.lats[0], self.lats[-1]]

        self.ax_tl_plan.set_aspect("auto")

        ocean = np.where(self.elevation < 0, self.depths, np.nan)
        self.ax_tl_plan.imshow(
            ocean, origin="lower", extent=extent,
            cmap=_bath_cmap(), vmin=0, vmax=5500,
            interpolation="bilinear", zorder=1)
        self.ax_tl_plan.imshow(
            tl_geo, origin="lower", extent=extent,
            cmap=_tl_cmap(), vmin=60, vmax=200,
            interpolation="bilinear",
            alpha=0.7, zorder=10)

        land = np.where(self.elevation >= 0, self.elevation, np.nan)
        self.ax_tl_plan.imshow(
            land, origin="lower", extent=extent,
            cmap=_land_cmap(), vmin=0, vmax=500,
            interpolation="bilinear", zorder=12)
        try:
            self.ax_tl_plan.contour(
                self.lon_2d, self.lat_2d, self.elevation,
                levels=[0], colors=["#ffffff"],
                linewidths=1.0, zorder=13)
        except Exception:
            pass

        self.ax_tl_plan.plot(
            CALVING_LON, CALVING_LAT, "*",
            color=_SOURCE, markersize=10, zorder=20)

        for rng, col, lbl in zip(
                DETECTOR_RANGES_M, _DETECTOR_VIS, DETECTOR_LABELS):
            dlat, dlon = haversine_forward(
                CALVING_LAT, CALVING_LON, 0.0, rng)
            arrived = front_range >= rng
            marker = "o" if not arrived else "D"
            ms = 5 if not arrived else 8
            self.ax_tl_plan.plot(
                dlon, dlat, marker, color=col,
                markersize=ms, zorder=20)
            t_arr = rng / SOUND_SPEED_REF
            status = (f"t={t_arr:.1f}s"
                      if arrived else f"t={t_arr:.1f}s ...")
            self.ax_tl_plan.annotate(
                f"{lbl} {status}", (dlon, dlat),
                textcoords="offset points", xytext=(8, 4),
                fontsize=7, color=col, zorder=21)

        self.ax_tl_plan.set_xlabel("Longitude (\u00b0)", color=_TEXT, fontsize=8)
        self.ax_tl_plan.set_ylabel("Latitude (\u00b0)", color=_TEXT, fontsize=8)
        self.ax_tl_plan.tick_params(colors=_TEXT, labelsize=6)

        wg_tag = f"{self.current_event.value}_m{self.current_month:02d}_f0"
        wg_path = TIMELAPSE_DIR / f"waveguide_{wg_tag}_000deg.npz"

        if wg_path.exists():
            data = np.load(str(wg_path))
            tl_wg = data["tl"]
            ranges_km = data["ranges"] / 1000.0
            depth_grid = data["depth_grid"]

            front_km = front_range / 1000.0
            tl_display = tl_wg.copy()
            mask_r = ranges_km > front_km
            tl_display[mask_r, :] = np.nan

            self.ax_tl_wg.imshow(
                tl_display.T, origin="upper", aspect="auto",
                extent=[ranges_km[0], ranges_km[-1],
                        depth_grid[-1], depth_grid[0]],
                cmap=_tl_cmap(), vmin=60, vmax=200,
                interpolation="bilinear")
            self.ax_tl_wg.set_xlabel(
                "Range (km)", color=_TEXT, fontsize=8)
            self.ax_tl_wg.set_ylabel(
                "Depth (m)", color=_TEXT, fontsize=8)
            self.ax_tl_wg.tick_params(colors=_TEXT, labelsize=6)

            self.ax_tl_wg.axvline(
                front_km, color=_DETECT,
                linestyle="-", linewidth=1.5, alpha=0.8)

        self.tl_clock_text.set_text(f"t = {t:.1f} s")
        self.tl_event_text.set_text(
            f"{_event_label(self.current_event)} | "
            f"{self._month_str()}")

        self.ax_tl_plan.set_title(
            "Plan View Timelapse", color=_FG, fontsize=10)
        self.ax_tl_wg.set_title(
            "Waveguide 000\u00b0 Timelapse", color=_FG, fontsize=10)

        self.fig.canvas.draw_idle()

    def _toggle_timelapse(self):
        self.timelapse_playing = not self.timelapse_playing
        if self.timelapse_playing:
            self.btn_play.label.set_text("Pause")
            self._run_timelapse()
        else:
            self.btn_play.label.set_text("Play")

    def _run_timelapse(self):
        if not self.timelapse_playing:
            return
        self.timelapse_frame = (self.timelapse_frame + 1) % 101
        self._update_timelapse_display()
        self.fig.canvas.flush_events()
        self.fig.canvas.start_event_loop(0.05)
        if self.timelapse_playing:
            try:
                self.fig.canvas.manager.window.after(
                    50, self._run_timelapse)
            except AttributeError:
                self.timelapse_playing = False
                self.btn_play.label.set_text("Play")

    def _step_timelapse(self, delta):
        self.timelapse_frame = max(
            0, min(100, self.timelapse_frame + delta))
        self._update_timelapse_display()

    def _append_console(self, text):
        self._tab3_lines.extend(text.split("\n"))
        self._tab3_scroll_offset = 0
        self._refresh_console_display()

    def _refresh_console_display(self):
        self.ax_console.clear()
        self.ax_console.set_facecolor("#0c1222")
        self.ax_console.set_xticks([])
        self.ax_console.set_yticks([])
        for spine in self.ax_console.spines.values():
            spine.set_color(_FAINT)

        visible = self._tab3_lines[
            self._tab3_scroll_offset:
            self._tab3_scroll_offset + self._tab3_visible_lines]

        for i, line in enumerate(visible):
            self.ax_console.text(
                0.01, 0.98 - i * 0.018, line,
                color=_FG, fontsize=7, family="monospace",
                transform=self.ax_console.transAxes,
                va="top")

        n_total = len(self._tab3_lines)
        self.ax_console.text(
            0.99, 0.01,
            f"{n_total} lines  [{self._tab3_scroll_offset}]",
            color=_FAINT, fontsize=6, ha="right",
            transform=self.ax_console.transAxes)

        self.fig.canvas.draw_idle()

    def _run_captured(self, task):
        if self._console_busy:
            return
        self._console_busy = True
        buf = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = buf
        try:
            task()
        except Exception as e:
            print(f"Error: {e}")
        finally:
            sys.stdout = old_stdout
        self._append_console(buf.getvalue())
        self._console_busy = False

    def _run_console_tl_ring(self):
        def task():
            freq = EVENT_FREQUENCIES[self.current_event]
            sl = source_level(self.current_event, freq)
            wind = self._wind_for_month()
            nl = wenz_noise(freq, wind, self._ice_at_source(self.current_month))
            threshold = sl - nl
            print(f"  [{self.current_event.value}  L{self.current_layer.value}  "
                  f"m{self.current_month:02d}  {self._month_str()}  {freq:.0f} Hz]")
            print(f"  TL Ring  {_event_label(self.current_event)}"
                  f"  {freq:.0f} Hz  {self._month_str()}")
            print()

            tag = self._tag()
            pv_path = LAYERS_DIR / f"planview_{tag}.npz"
            if not pv_path.exists():
                print("  No planview data")
                return

            data = np.load(str(pv_path))
            tl = data["tl"]
            ranges = data["ranges"]

            for rng, lbl in zip(DETECTOR_RANGES_M, DETECTOR_LABELS):
                ir = np.argmin(np.abs(ranges - rng))
                actual_r = ranges[ir] / 1000.0
                print(f"  Detector {lbl}  {rng/1000:.0f} km"
                      f"  (range index {ir}, {actual_r:.1f} km)")
                print(f"    {'Brg':>5s}  {'TL':>8s}  Notes")

                water_tl = []
                for itheta in range(0, 360, 15):
                    tl_val = float(tl[ir, itheta])
                    notes = ""
                    if itheta in self.land_bearings:
                        notes = " L"
                    elif tl_val > threshold:
                        notes = " *"
                    else:
                        water_tl.append(tl_val)
                    print(f"    {itheta:5d}  {tl_val:8.2f}{notes}")

                if water_tl:
                    print(f"\n  Water: min={min(water_tl):.1f}"
                          f"  max={max(water_tl):.1f}"
                          f"  spread={max(water_tl)-min(water_tl):.1f} dB")
                print()
        self._run_captured(task)

    def _run_console_detect(self):
        def task():
            freq = EVENT_FREQUENCIES[self.current_event]
            sl = source_level(self.current_event, freq)
            wind = self._wind_for_month()
            nl_source = wenz_noise(freq, wind, self._ice_at_source(self.current_month))
            threshold = sl - nl_source
            print(f"  [{self.current_event.value}  L{self.current_layer.value}  "
                  f"m{self.current_month:02d}  {self._month_str()}  {freq:.0f} Hz]")
            print(f"  Detection  {_event_label(self.current_event)}"
                  f"  {freq:.0f} Hz  {self._month_str()}")
            print(f"  SL={sl:.0f}  NL(src)={nl_source:.0f}"
                  f"  threshold={threshold:.0f} dB TL")
            print()

            tag = self._tag()
            pv_path = LAYERS_DIR / f"planview_{tag}.npz"
            if not pv_path.exists():
                print("  No planview data")
                return

            data = np.load(str(pv_path))
            tl = data["tl"]
            ranges = data["ranges"]

            for bearing in range(0, 360, 15):
                parts = [f"  {bearing:03d}"]
                for rng, lbl in zip(DETECTOR_RANGES_M, DETECTOR_LABELS):
                    ir = np.argmin(np.abs(ranges - rng))
                    itheta = bearing % tl.shape[1]
                    tl_val = float(tl[ir, itheta])
                    ice_c = self._ice_at_bearing(
                        bearing, rng, self.current_month)
                    nl_local = wenz_noise(freq, wind, ice_c)
                    snr = sl - tl_val - nl_local
                    parts.append(
                        f"  {lbl}={snr:+.0f}")
                land = " L" if bearing in self.land_bearings else ""
                print("".join(parts) + land)
        self._run_captured(task)

    def _run_console_sobol(self):
        def task():
            surr_path = SURROGATES_DIR / "surrogates_3dpe.pkl"
            if not surr_path.exists():
                print("  No surrogates found. Run Phase 3.")
                return
            from .sensitivity import load_surrogates
            _, sobol = load_surrogates(str(surr_path))
            freq = EVENT_FREQUENCIES[self.current_event]
            print(f"  [{self.current_event.value}  L{self.current_layer.value}  "
                  f"m{self.current_month:02d}  {self._month_str()}  {freq:.0f} Hz]")
            print(f"  Sobol  {_event_label(self.current_event)}"
                  f"  {self._month_str()}")
            print()
            for bearing in sorted(sobol.keys()):
                if bearing % 15 != 0:
                    continue
                for freq in sorted(sobol[bearing].keys()):
                    si = sobol[bearing][freq]
                    s1 = si["S1"]
                    names = si["names"]
                    line = f"  {bearing:03d}  f={freq:.0f}Hz "
                    for n, v in zip(names, s1):
                        line += f"  {n}={v:.3f}"
                    print(line)
        self._run_captured(task)

    def _run_console_pe_direct(self):
        def task():
            event = self.current_event
            layer = self.current_layer
            freq = EVENT_FREQUENCIES[event]
            sl = source_level(event, freq)
            print(f"  PE Direct  {_event_label(event)}  "
                  f"L{layer.value}  {freq:.0f} Hz")
            print(f"  TL across all months at each detector (brute-force PE)")
            print()

            all_months = sorted(self.index.get("months", []))
            if not all_months:
                print("  No months in index")
                return

            month_tl = {}
            for m in all_months:
                tag = self._make_tag(event, m, layer,
                                     freq_tag=self.iceberg_freq_tag)
                pv_path = LAYERS_DIR / f"planview_{tag}.npz"
                if not pv_path.exists():
                    continue
                data = np.load(str(pv_path))
                month_tl[m] = (data["tl"], data["ranges"])

            if not month_tl:
                print("  No planview data found")
                return

            print(f"  Months loaded: {sorted(month_tl.keys())}")
            print()

            for rng, lbl in zip(DETECTOR_RANGES_M, DETECTOR_LABELS):
                print(f"  Detector {lbl}  {rng/1000:.0f} km")
                header = f"    {'Brg':>5s}"
                for m in sorted(month_tl.keys()):
                    header += f"  {MONTH_LABELS.get(m, '')[0:3]:>5s}"
                header += f"  {'Min':>6s}  {'Max':>6s}  {'Range':>6s}  {'Std':>6s}"
                print(header)

                for bearing in range(0, 360, 15):
                    line = f"    {bearing:5d}"
                    vals = []
                    for m in sorted(month_tl.keys()):
                        tl, ranges = month_tl[m]
                        ir = np.argmin(np.abs(ranges - rng))
                        itheta = bearing % tl.shape[1]
                        v = float(tl[ir, itheta])
                        vals.append(v)
                        line += f"  {v:5.0f}"

                    if vals:
                        arr = np.array(vals)
                        valid = arr[arr < 250]
                        if len(valid) > 0:
                            line += (f"  {np.min(valid):6.1f}"
                                     f"  {np.max(valid):6.1f}"
                                     f"  {np.max(valid)-np.min(valid):6.1f}"
                                     f"  {np.std(valid):6.1f}")
                        else:
                            line += "    all > 250 dB"
                    land = " L" if bearing in self.land_bearings else ""
                    print(line + land)
                print()

            wind_data = self.index.get("monthly_wind", {})
            print(f"  Monthly wind speed [m/s]:")
            wline = "    "
            for m in sorted(month_tl.keys()):
                w = wind_data.get(str(m), 10.0)
                wline += f"  {MONTH_LABELS.get(m, '')[0:3]:>5s}={w:.1f}"
            print(wline)

            env_data = self.index.get("monthly_env", {})
            if env_data:
                print()
                print(f"  Monthly environment (ref=July):")
                print(f"    {'Mon':>5s}  {'T_mean':>7s}  {'S_mean':>7s}"
                      f"  {'dT':>6s}  {'dS':>6s}  {'Wind':>5s}")
                for m in sorted(month_tl.keys()):
                    e = env_data.get(str(m))
                    if e is None:
                        continue
                    print(f"    {MONTH_LABELS.get(m, '')[0:3]:>5s}"
                          f"  {e['T_mean']:7.2f}"
                          f"  {e['S_mean']:7.2f}"
                          f"  {e['delta_T']:+6.2f}"
                          f"  {e['delta_S']:+6.2f}"
                          f"  {e['wind']:5.1f}")

        self._run_captured(task)

    def _run_console_validate(self):
        def task():
            event = self.current_event
            freq = EVENT_FREQUENCIES[event]
            layer = self.current_layer
            print(f"  Validate  {_event_label(event)}  "
                  f"L{layer.value}  {freq:.0f} Hz")
            print(f"  PCE surrogate vs actual PE — per month")
            print()

            surr_path = SURROGATES_DIR / "surrogates_3dpe.pkl"
            if not surr_path.exists():
                print("  No surrogates found. Run Phase 3.")
                return

            env_data = self.index.get("monthly_env", {})
            if not env_data:
                print("  No monthly_env in index. Re-run precompute to update index.")
                return

            from .sensitivity import load_surrogates, evaluate_pce
            surrogates, _ = load_surrogates(str(surr_path))

            z_src = EVENT_SOURCE_DEPTHS[event]
            c_bot_nominal = 1650.0
            all_months = sorted(self.index.get("months", []))

            test_bearings = list(range(0, 360, 45))

            for bearing in test_bearings:
                if bearing not in surrogates:
                    continue
                freq_surrs = surrogates[bearing]
                if not freq_surrs:
                    continue

                closest_freq = min(freq_surrs.keys(),
                                   key=lambda f: abs(f - freq))

                entry = freq_surrs.get(closest_freq)
                if entry is None:
                    continue
                surr, joint = entry

                print(f"  Bearing {bearing:03d}  surrogate freq={closest_freq:.0f} Hz")
                print(f"    {'Mon':>5s}  {'PE_TL':>7s}  {'PCE_TL':>7s}"
                      f"  {'Error':>7s}  {'dT':>6s}  {'dS':>6s}")

                errors = []
                for m in all_months:
                    e = env_data.get(str(m))
                    if e is None:
                        continue

                    tag = self._make_tag(event, m, LayerConfig.L4_SURFACE)
                    pv_path = LAYERS_DIR / f"planview_{tag}.npz"
                    if not pv_path.exists():
                        continue

                    data = np.load(str(pv_path))
                    tl = data["tl"]
                    ranges = data["ranges"]

                    ir_mid = len(ranges) // 2
                    itheta = bearing % tl.shape[1]
                    pe_tl = float(tl[ir_mid, itheta])

                    params = np.array([
                        e["delta_T"], e["delta_S"],
                        c_bot_nominal, z_src])
                    try:
                        pce_tl = evaluate_pce(surr, params)
                    except Exception:
                        pce_tl = float("nan")

                    err = pce_tl - pe_tl
                    if pe_tl < 250:
                        errors.append(abs(err))

                    flag = ""
                    if abs(err) > 5.0:
                        flag = "  ***"
                    elif abs(err) > 2.0:
                        flag = "  *"

                    print(f"    {MONTH_LABELS.get(m, '')[0:3]:>5s}"
                          f"  {pe_tl:7.1f}  {pce_tl:7.1f}"
                          f"  {err:+7.1f}"
                          f"  {e['delta_T']:+6.2f}"
                          f"  {e['delta_S']:+6.2f}{flag}")

                if errors:
                    print(f"    Mean |error| = {np.mean(errors):.1f} dB"
                          f"  Max |error| = {np.max(errors):.1f} dB")
                    if np.max(errors) > 5.0:
                        print(f"    *** Surrogate deviates > 5 dB"
                              f" — PE brute-force justified")
                    elif np.max(errors) < 2.0:
                        print(f"    Surrogate adequate (< 2 dB error)")
                    else:
                        print(f"    Surrogate marginal (2-5 dB error)")
                print()

        self._run_captured(task)

    def _run_console_copy(self):
        text = "\n".join(self._tab3_lines)
        copied = False
        try:
            from subprocess import Popen, PIPE
            for cmd in [["xclip", "-selection", "clipboard"],
                        ["xsel", "--clipboard", "--input"],
                        ["pbcopy"],
                        ["wl-copy"]]:
                try:
                    p = Popen(cmd, stdin=PIPE)
                    p.communicate(text.encode("utf-8"))
                    if p.returncode == 0:
                        copied = True
                        break
                except FileNotFoundError:
                    continue
        except Exception:
            pass
        if not copied:
            try:
                w = self.fig.canvas.manager.window
                if hasattr(w, "clipboard_clear"):
                    w.clipboard_clear()
                    w.clipboard_append(text)
                    copied = True
                elif hasattr(w, "clipboard"):
                    cb = w.clipboard()
                    if hasattr(cb, "setText"):
                        from matplotlib.backends.qt_compat import QtWidgets
                        QtWidgets.QApplication.clipboard().setText(text)
                        copied = True
            except Exception:
                pass
        if copied:
            self._append_console(
                f"  Copied {len(self._tab3_lines)} lines to clipboard.")
        else:
            self._append_console(
                "  Copy failed: no clipboard tool found"
                " (install xclip or xsel).")

    def _run_console_clear(self):
        self._tab3_lines = []
        self._tab3_scroll_offset = 0
        self._refresh_console_display()

    def _build_environment_summary(self):
        freq = EVENT_FREQUENCIES[self.current_event]
        sl = source_level(self.current_event, freq)
        wind = self._wind_for_month()
        nl = wenz_noise(freq, wind, self._ice_at_source(self.current_month))
        threshold = sl - nl
        _, _, channel = _antarctic_ssp()

        lines = [
            f"  Environment  {self._month_str()}",
            "",
            f"  Wind:    {wind:.1f} m/s",
            f"  Ice:     0%",
            f"  Channel: {channel:.0f} m",
            "",
            f"  {_event_label(self.current_event)} @ {freq:.0f} Hz",
            f"  SL={sl:.0f}  NL={nl:.0f}"
            f"  threshold={threshold:.0f} dB TL",
            "",
            f"  Land-obstructed bearings: {sorted(self.land_bearings)}",
            "",
            f"  Precomputed: {self.precomputed_available}",
        ]

        if self.precomputed_available:
            n_layers = len(list(LAYERS_DIR.glob("planview_*.npz")))
            n_wg = len(list(LAYERS_DIR.glob("waveguide_*.npz")))
            n_tl = len(list(TIMELAPSE_DIR.glob("planview_*.npz")))
            surr = (SURROGATES_DIR / "surrogates_3dpe.pkl").exists()
            n_global = len(list(GLOBAL_DIR.glob("global_*.npz"))) if GLOBAL_DIR.exists() else 0
            lines.append(f"    planview: {n_layers} files")
            lines.append(f"    waveguide: {n_wg} files")
            lines.append(f"    timelapse: {n_tl} files")
            lines.append(f"    surrogates: {'yes' if surr else 'no'}")
            lines.append(f"    global: {n_global} files")

        return lines

    def _on_click(self, event):
        if self.freq_select_visible:
            self._on_freq_overlay_click(event)
            return
        if self.sniper_visible:
            self._on_sniper_click(event)
            return

    def _on_scroll(self, event):
        if self.current_tab == 4:
            if event.button == "up":
                self._tab3_scroll_offset = max(
                    0, self._tab3_scroll_offset - 3)
            elif event.button == "down":
                self._tab3_scroll_offset = min(
                    max(0, len(self._tab3_lines)
                        - self._tab3_visible_lines),
                    self._tab3_scroll_offset + 3)
            self._refresh_console_display()

    def _on_key_press(self, event):
        if event.key == "escape":
            self._toggle_sniper()
            return

        if self.sniper_visible:
            return

        if event.key in ("1", "f1"):
            self._show_tab(0)
        elif event.key in ("2", "f2"):
            self._show_tab(1)
        elif event.key in ("3", "f3"):
            self._show_tab(2)
        elif event.key in ("4", "f4"):
            self._show_tab(3)
        elif event.key in ("5", "f5"):
            self._show_tab(4)
        elif event.key == "6":
            self.current_zoom = 50
            self._refresh_current_tab()
        elif event.key == "0":
            self.current_zoom = 200
            self._refresh_current_tab()
        elif event.key == "right":
            if self.current_tab == 1:
                self._set_bearing(
                    (self.current_bearing + 15) % 360)
            else:
                events = list(EventType)
                idx = events.index(self.current_event)
                self.current_event = events[
                    (idx + 1) % len(events)]
                self._tab3_lines = []
                self._refresh_current_tab()
        elif event.key == "left":
            if self.current_tab == 1:
                self._set_bearing(
                    (self.current_bearing - 15) % 360)
            else:
                events = list(EventType)
                idx = events.index(self.current_event)
                self.current_event = events[
                    (idx - 1) % len(events)]
                self._tab3_lines = []
                self._refresh_current_tab()
        elif event.key == "up":
            if self.current_tab == 4:
                self._tab3_scroll_offset = max(
                    0, self._tab3_scroll_offset - 5)
                self._refresh_console_display()
            else:
                events = list(EventType)
                idx = events.index(self.current_event)
                self.current_event = events[
                    (idx + 1) % len(events)]
                self._tab3_lines = []
                self._refresh_current_tab()
        elif event.key == "down":
            if self.current_tab == 4:
                self._tab3_scroll_offset = min(
                    max(0, len(self._tab3_lines)
                        - self._tab3_visible_lines),
                    self._tab3_scroll_offset + 5)
                self._refresh_console_display()
            else:
                events = list(EventType)
                idx = events.index(self.current_event)
                self.current_event = events[
                    (idx - 1) % len(events)]
                self._tab3_lines = []
                self._refresh_current_tab()
        elif event.key == "]":
            self.current_month = self.current_month % 12 + 1
            self._tab3_lines = []
            self._refresh_current_tab()
        elif event.key == "[":
            self.current_month = (
                self.current_month - 2) % 12 + 1
            self._tab3_lines = []
            self._refresh_current_tab()
        elif event.key == "b":
            self.show_bath = not self.show_bath
            self._refresh_current_tab()
        elif event.key == "t":
            self.show_tl = not self.show_tl
            self._refresh_current_tab()
        elif event.key == "d":
            self.show_detect = not self.show_detect
            self._refresh_current_tab()
        elif event.key == "c":
            self._toggle_duplex()
        elif event.key == " ":
            if self.current_tab == 2:
                self._toggle_timelapse()
        elif event.key == ".":
            if self.current_tab == 2:
                self._step_timelapse(1)
        elif event.key == ",":
            if self.current_tab == 2:
                self._step_timelapse(-1)
        elif event.key == "s":
            self.fig.savefig(
                f"plm_{self._tag()}.png", dpi=150,
                facecolor=_BG, bbox_inches="tight")
        elif event.key == "q":
            plt.close(self.fig)


def launch(gebco_path: str = None):
    viewer = Viewer(gebco_path=gebco_path)
    viewer.show()
