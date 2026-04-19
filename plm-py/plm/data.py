"""
Module: data
Description: Environmental data loaders for GEBCO, GLORYS12V1, ERA5, NSIDC-0051, and Dutkiewicz lithology with cylindrical grid construction
"""
from __future__ import annotations
import numpy as np
from pathlib import Path
from .types import (
    SSProfile, Bathymetry, FloorProperties, IceBoundary, NO_ICE,
    CALVING_LAT, CALVING_LON, R_EARTH, SOUND_SPEED_REF,
    GLACIAL_DIAMICTON, LITHOLOGY_TABLE, N_THETA, BEARING_STEP,
)
from .physics import mackenzie_speed_profile, mk_ssp


def load_gebco(filepath: str, lat_min: float = None, lat_max: float = None,
               lon_min: float = None, lon_max: float = None) -> dict:
    import xarray as xr
    ds = xr.open_dataset(filepath)
    lat_key = "lat" if "lat" in ds else "latitude"
    lon_key = "lon" if "lon" in ds else "longitude"
    elev_key = "elevation" if "elevation" in ds else "z"
    if all(v is not None for v in (lat_min, lat_max, lon_min, lon_max)):
        ds = ds.sel(**{
            lat_key: slice(
                min(lat_min, lat_max), max(lat_min, lat_max)),
            lon_key: slice(
                min(lon_min, lon_max), max(lon_min, lon_max)),
        })
    lat = ds[lat_key].values.astype(np.float64)
    lon = ds[lon_key].values.astype(np.float64)
    elev = ds[elev_key].values.astype(np.float64)
    if lat.size > 1 and lat[1] < lat[0]:
        lat = lat[::-1]
        elev = elev[::-1, :]
    return {"lat": lat, "lon": lon, "elevation": elev}


def load_gebco_global(filepath: str, subsample: int = 4) -> dict:
    import xarray as xr
    ds = xr.open_dataset(filepath)
    lat_key = "lat" if "lat" in ds else "latitude"
    lon_key = "lon" if "lon" in ds else "longitude"
    elev_key = "elevation" if "elevation" in ds else "z"
    lat = ds[lat_key].values[::subsample].astype(np.float64)
    lon = ds[lon_key].values[::subsample].astype(np.float64)
    elev = ds[elev_key].values[::subsample, ::subsample].astype(np.float32)
    if lat.size > 1 and lat[1] < lat[0]:
        lat = lat[::-1]
        elev = elev[::-1, :]
    return {"lat": lat, "lon": lon, "elevation": elev}


def subset_gebco(gebco: dict, lat_min: float, lat_max: float,
                 lon_min: float, lon_max: float) -> dict:
    lat = gebco["lat"]
    lon = gebco["lon"]
    elev = gebco["elevation"]
    lat_mask = (lat >= lat_min) & (lat <= lat_max)
    lon_mask = (lon >= lon_min) & (lon <= lon_max)
    if np.sum(lat_mask) < 10 or np.sum(lon_mask) < 10:
        return gebco
    return {
        "lat": lat[lat_mask],
        "lon": lon[lon_mask],
        "elevation": elev[np.ix_(lat_mask, lon_mask)],
    }


def gebco_depth_at(gebco: dict, lat: float, lon: float) -> float:
    return max(0.0, -_bilinear_2d(
        gebco["lat"], gebco["lon"], gebco["elevation"], lat, lon))


def build_bathymetry_cylinder(gebco: dict, lat0: float, lon0: float,
                              nr: int, ntheta: int, dr: float) -> tuple:
    update_interval = max(1, int(1000.0 / dr))
    n_env = max(1, (nr + update_interval - 1) // update_interval)
    depths = np.zeros((n_env, ntheta), dtype=np.float64)
    bearings_rad = np.linspace(0, 2.0 * np.pi, ntheta, endpoint=False)
    for i_env in range(n_env):
        ir = i_env * update_interval
        r = (ir + 1) * dr
        delta = r / R_EARTH
        lat0_r = np.radians(lat0)
        t_lats = np.degrees(
            np.arcsin(np.sin(lat0_r) * np.cos(delta)
                      + np.cos(lat0_r) * np.sin(delta) * np.cos(bearings_rad)))
        t_lons = lon0 + np.degrees(
            np.arctan2(np.sin(bearings_rad) * np.sin(delta) * np.cos(lat0_r),
                       np.cos(delta) - np.sin(lat0_r) * np.sin(np.radians(t_lats))))
        for it in range(ntheta):
            depths[i_env, it] = gebco_depth_at(gebco, t_lats[it], t_lons[it])
    return depths, update_interval


def extract_transect(gebco: dict, lat0: float, lon0: float,
                     bearing_deg: float, max_range_km: float = 200.0,
                     n_points: int = 500) -> Bathymetry:
    lat = gebco["lat"]
    lon = gebco["lon"]
    elev = gebco["elevation"]
    ranges_m = np.linspace(0, max_range_km * 1000, n_points)
    delta = ranges_m / R_EARTH
    lat0_r = np.radians(lat0)
    bearing_r = np.radians(bearing_deg)
    t_lats = np.degrees(
        np.arcsin(np.sin(lat0_r) * np.cos(delta)
                  + np.cos(lat0_r) * np.sin(delta) * np.cos(bearing_r)))
    t_lons = lon0 + np.degrees(
        np.arctan2(np.sin(bearing_r) * np.sin(delta) * np.cos(lat0_r),
                   np.cos(delta) - np.sin(lat0_r) * np.sin(np.radians(t_lats))))
    depths = np.zeros(n_points, dtype=np.float64)
    for i in range(n_points):
        depths[i] = max(0.0, -_bilinear_2d(lat, lon, elev, t_lats[i], t_lons[i]))
    return Bathymetry(ranges=ranges_m, depths=depths)


def extract_transects(gebco: dict, max_range_km: float = 200.0,
                      n_points: int = 500,
                      lat0: float = CALVING_LAT,
                      lon0: float = CALVING_LON) -> dict:
    bearings = np.arange(0, 360, BEARING_STEP)
    return {
        int(b): extract_transect(gebco, lat0, lon0, b, max_range_km, n_points)
        for b in bearings
    }


def load_glorys(filepath: str) -> dict:
    import xarray as xr
    ds = xr.open_dataset(filepath)
    lat = ds["latitude"].values.astype(np.float64)
    lon = ds["longitude"].values.astype(np.float64)
    depth = ds["depth"].values.astype(np.float64)
    time = ds["time"].values
    temp = ds["thetao"].values
    sal = ds["so"].values
    if lat.size > 1 and lat[1] < lat[0]:
        lat = lat[::-1]
        temp = temp[:, :, ::-1, :]
        sal = sal[:, :, ::-1, :]
    months = np.array([
        np.datetime64(t, "M").astype(int) % 12 + 1
        for t in time
    ], dtype=np.int32)
    return {
        "lat": lat, "lon": lon, "depth": depth,
        "months": months, "temperature": temp, "salinity": sal,
    }


def glorys_ssp_at(glorys: dict, lat: float, lon: float, month: int) -> SSProfile:
    glat = glorys["lat"]
    glon = glorys["lon"]
    depth = glorys["depth"]
    months = glorys["months"]
    tidx = np.where(months == month)[0]
    if len(tidx) == 0:
        tidx = np.array([0])
    tidx = tidx[0]
    temp_3d = glorys["temperature"][tidx]
    sal_3d = glorys["salinity"][tidx]
    ilat = np.clip(np.searchsorted(glat, lat), 0, len(glat) - 1)
    ilon = np.clip(np.searchsorted(glon, lon), 0, len(glon) - 1)
    if ilat > 0 and abs(lat - glat[ilat - 1]) < abs(lat - glat[ilat]):
        ilat -= 1
    if ilon > 0 and abs(lon - glon[ilon - 1]) < abs(lon - glon[ilon]):
        ilon -= 1
    t_profile = temp_3d[:, ilat, ilon]
    s_profile = sal_3d[:, ilat, ilon]
    valid = np.isfinite(t_profile) & np.isfinite(s_profile)
    if not np.any(valid):
        return SSProfile(
            depths=np.array([0.0, 5000.0]),
            speeds=np.array([SOUND_SPEED_REF, SOUND_SPEED_REF]))
    d_valid = depth[valid]
    c_valid = mackenzie_speed_profile(t_profile[valid], s_profile[valid], d_valid)
    return SSProfile(depths=d_valid, speeds=c_valid)


def build_ssp_cylinder(glorys: dict, lat0: float, lon0: float,
                       nr: int, ntheta: int, dr: float,
                       depth_grid: np.ndarray, month: int) -> tuple:
    nz = len(depth_grid)
    update_interval = max(1, int(5000.0 / dr))
    n_ssp = max(1, (nr + update_interval - 1) // update_interval)
    c_field = np.full((n_ssp, ntheta, nz), SOUND_SPEED_REF, dtype=np.float64)
    bearings_rad = np.linspace(0, 2.0 * np.pi, ntheta, endpoint=False)

    for i_ssp in range(n_ssp):
        ir = i_ssp * update_interval
        r = (ir + 1) * dr
        delta = r / R_EARTH
        lat0_r = np.radians(lat0)
        t_lats = np.degrees(
            np.arcsin(np.sin(lat0_r) * np.cos(delta)
                      + np.cos(lat0_r) * np.sin(delta) * np.cos(bearings_rad)))
        t_lons = lon0 + np.degrees(
            np.arctan2(np.sin(bearings_rad) * np.sin(delta) * np.cos(lat0_r),
                       np.cos(delta) - np.sin(lat0_r) * np.sin(np.radians(t_lats))))

        for it in range(ntheta):
            ssp = glorys_ssp_at(glorys, t_lats[it], t_lons[it], month)
            c_interp = np.interp(depth_grid, ssp.depths, ssp.speeds,
                                 left=ssp.speeds[0], right=ssp.speeds[-1])
            c_field[i_ssp, it, :] = c_interp

    return c_field, update_interval


def load_era5(filepath: str) -> dict:
    import xarray as xr
    ds = xr.open_dataset(filepath)
    lat = ds["latitude"].values.astype(np.float64)
    lon = ds["longitude"].values.astype(np.float64)
    time_key = "time" if "time" in ds else "valid_time"
    time = ds[time_key].values
    if "u10" in ds and "v10" in ds:
        u10 = ds["u10"].values
        v10 = ds["v10"].values
        wind = np.sqrt(u10 ** 2 + v10 ** 2)
    elif "si10" in ds:
        wind = ds["si10"].values
    else:
        raise RuntimeError(
            f"ERA5 file has no wind variables (u10/v10 or si10): "
            f"{list(ds.data_vars)}")
    if "swh" in ds:
        wave_height = ds["swh"].values
    else:
        wave_height = None
    if lat.size > 1 and lat[0] > lat[-1]:
        lat = lat[::-1]
        wind = wind[:, ::-1, :]
        if wave_height is not None:
            wave_height = wave_height[:, ::-1, :]
    months = np.array([
        np.datetime64(t, "M").astype(int) % 12 + 1
        for t in time
    ], dtype=np.int32)
    result = {"lat": lat, "lon": lon, "months": months, "wind": wind}
    if wave_height is not None:
        result["wave_height"] = wave_height
    return result


def era5_wind_at(era5: dict, lat: float, lon: float, month: int) -> float:
    months = era5["months"]
    tidx = np.where(months == month)[0]
    if len(tidx) == 0:
        raise RuntimeError(
            f"ERA5 data has no records for month {month}, "
            f"available months: {sorted(set(months))}")
    wind_slice = np.mean(era5["wind"][tidx], axis=0)
    return float(_bilinear_2d(era5["lat"], era5["lon"], wind_slice, lat, lon))


def era5_wave_height_at(era5: dict, lat: float, lon: float, month: int) -> float:
    if "wave_height" not in era5:
        wind = era5_wind_at(era5, lat, lon, month)
        return 0.22 * wind ** 2 / 9.81
    months = era5["months"]
    tidx = np.where(months == month)[0]
    if len(tidx) == 0:
        raise RuntimeError(
            f"ERA5 wave height data has no records for month {month}, "
            f"available months: {sorted(set(months))}")
    wh_slice = np.mean(era5["wave_height"][tidx], axis=0)
    return float(_bilinear_2d(era5["lat"], era5["lon"], wh_slice, lat, lon))


def load_nsidc(filepath: str) -> dict:
    nsidc_path = Path(filepath)
    if nsidc_path.is_dir():
        monthly = {}
        for nc_file in sorted(nsidc_path.glob("NSIDC*_????????_*.nc")):
            name = nc_file.stem
            parts = name.split("_")
            date_part = [p for p in parts if len(p) == 8 and p.isdigit()]
            if not date_part:
                continue
            month = int(date_part[0][4:6])
            if month not in monthly:
                monthly[month] = []
            monthly[month].append(str(nc_file))
        if not monthly:
            return {"default_concentration": 0.0}
        import xarray as xr
        grids = {}
        for month, files in monthly.items():
            accum = []
            for f in files:
                try:
                    ds = xr.open_dataset(f)
                    conc_keys = [k for k in ds.data_vars
                                 if "concentration" in k.lower()
                                 or k.startswith("F") or k.startswith("N")]
                    if not conc_keys:
                        conc_keys = [k for k in ds.data_vars
                                     if k not in ("latitude", "longitude",
                                                  "time", "crs")]
                    if conc_keys:
                        raw = ds[conc_keys[0]].values.squeeze().astype(np.float32)
                        conc = np.where((raw >= 0) & (raw <= 250),
                                        raw / 250.0, np.nan)
                        accum.append(conc)
                    ds.close()
                except Exception:
                    continue
            if accum:
                stacked = np.stack(accum, axis=0)
                grids[month] = np.nanmean(stacked, axis=0)
        if not grids:
            return {"default_concentration": 0.0}
        return {"grids": grids}
    else:
        return {"default_concentration": 0.0}


def _nsidc_forward(lat, lon):
    a = 6378273.0
    b = 6356889.449
    e = np.sqrt(1.0 - (b / a) ** 2)
    phi = np.radians(lat)
    lam = np.radians(lon)
    phi_c = np.radians(-70.0)
    lam_0 = np.radians(0.0)
    t = (np.tan(np.pi / 4.0 + phi / 2.0)
         / ((1.0 + e * np.sin(phi))
            / (1.0 - e * np.sin(phi))) ** (e / 2.0))
    t_c = (np.tan(np.pi / 4.0 + phi_c / 2.0)
           / ((1.0 + e * np.sin(phi_c))
              / (1.0 - e * np.sin(phi_c))) ** (e / 2.0))
    m_c = np.cos(phi_c) / np.sqrt(1.0 - e ** 2 * np.sin(phi_c) ** 2)
    rho = a * m_c * t / t_c
    x = rho * np.sin(lam - lam_0)
    y = rho * np.cos(lam - lam_0)
    return x, y


def _nsidc_inverse(x, y):
    a = 6378273.0
    b = 6356889.449
    e = np.sqrt(1.0 - (b / a) ** 2)
    phi_c = np.radians(-70.0)
    lam_0 = np.radians(0.0)
    t_c = (np.tan(np.pi / 4.0 + phi_c / 2.0)
           / ((1.0 + e * np.sin(phi_c))
              / (1.0 - e * np.sin(phi_c))) ** (e / 2.0))
    m_c = np.cos(phi_c) / np.sqrt(1.0 - e ** 2 * np.sin(phi_c) ** 2)
    rho = np.sqrt(x ** 2 + y ** 2)
    t = rho * t_c / max(a * m_c, 1.0) if rho > 0.0 else 0.0
    lam = lam_0 + np.arctan2(x, y)
    phi = 2.0 * np.arctan(t) - np.pi / 2.0
    for _ in range(10):
        phi = (2.0 * np.arctan(
            t * ((1.0 + e * np.sin(phi))
                 / (1.0 - e * np.sin(phi))) ** (e / 2.0))
               - np.pi / 2.0)
    return np.degrees(phi), np.degrees(lam)


def nsidc_concentration_at(nsidc: dict, lat: float, lon: float,
                           month: int) -> float:
    if "grids" not in nsidc:
        return nsidc.get("default_concentration", 0.0)
    grids = nsidc["grids"]
    if month not in grids:
        return 0.0
    grid = grids[month]
    x, y = _nsidc_forward(lat, lon)
    nx, ny = grid.shape[1], grid.shape[0]
    x0 = -3950000.0
    y0 = 4350000.0
    cell = 25000.0
    col = int((x - x0) / cell)
    row = int((y0 - y) / cell)
    if 0 <= row < ny and 0 <= col < nx:
        val = grid[row, col]
        if np.isfinite(val):
            return float(np.clip(val, 0.0, 1.0))
    return 0.0


def build_ice_cylinder(nsidc: dict, lat0: float, lon0: float,
                       nr: int, ntheta: int, dr: float,
                       month: int) -> tuple:
    update_interval = max(1, int(5000.0 / dr))
    n_env = max(1, (nr + update_interval - 1) // update_interval)
    conc = np.zeros((n_env, ntheta), dtype=np.float64)
    if "grids" not in nsidc:
        return conc, update_interval
    bearings_rad = np.linspace(0, 2.0 * np.pi, ntheta, endpoint=False)
    for i_env in range(n_env):
        ir = i_env * update_interval
        r = (ir + 1) * dr
        delta = r / R_EARTH
        lat0_r = np.radians(lat0)
        t_lats = np.degrees(
            np.arcsin(np.sin(lat0_r) * np.cos(delta)
                      + np.cos(lat0_r) * np.sin(delta) * np.cos(bearings_rad)))
        t_lons = lon0 + np.degrees(
            np.arctan2(np.sin(bearings_rad) * np.sin(delta) * np.cos(lat0_r),
                       np.cos(delta) - np.sin(lat0_r) * np.sin(np.radians(t_lats))))
        for it in range(ntheta):
            conc[i_env, it] = nsidc_concentration_at(
                nsidc, t_lats[it], t_lons[it], month)
    return conc, update_interval


def build_surface_cylinder(era5: dict, lat0: float, lon0: float,
                           nr: int, ntheta: int, dr: float,
                           month: int) -> tuple:
    update_interval = max(1, int(5000.0 / dr))
    n_env = max(1, (nr + update_interval - 1) // update_interval)
    sigma = np.zeros((n_env, ntheta), dtype=np.float64)
    bearings_rad = np.linspace(0, 2.0 * np.pi, ntheta, endpoint=False)
    for i_env in range(n_env):
        ir = i_env * update_interval
        r = (ir + 1) * dr
        delta = r / R_EARTH
        lat0_r = np.radians(lat0)
        t_lats = np.degrees(
            np.arcsin(np.sin(lat0_r) * np.cos(delta)
                      + np.cos(lat0_r) * np.sin(delta) * np.cos(bearings_rad)))
        t_lons = lon0 + np.degrees(
            np.arctan2(np.sin(bearings_rad) * np.sin(delta) * np.cos(lat0_r),
                       np.cos(delta) - np.sin(lat0_r) * np.sin(np.radians(t_lats))))
        for it in range(ntheta):
            hs = era5_wave_height_at(era5, t_lats[it], t_lons[it], month)
            sigma[i_env, it] = hs / (2.0 * np.sqrt(2.0))
    return sigma, update_interval


def load_dutkiewicz(filepath: str) -> dict:
    try:
        from scipy.io import netcdf_file
        f = netcdf_file(filepath, 'r')
        lat = f.variables['lat'][:].copy().astype(np.float64)
        lon = f.variables['lon'][:].copy().astype(np.float64)
        z = f.variables['z'][:].copy().astype(np.int16)
        f.close()
        if lat.size > 1 and lat[1] < lat[0]:
            lat = lat[::-1]
            z = z[::-1, :]
        return {"lat": lat, "lon": lon, "lithology": z}
    except Exception:
        return {"default": GLACIAL_DIAMICTON}


def dutkiewicz_floor_at(dutkiewicz: dict, lat: float, lon: float) -> FloorProperties:
    if "lithology" not in dutkiewicz:
        return dutkiewicz.get("default", GLACIAL_DIAMICTON)
    glat = dutkiewicz["lat"]
    glon = dutkiewicz["lon"]
    lith = dutkiewicz["lithology"]
    ilat = np.clip(np.searchsorted(glat, lat), 0, len(glat) - 1)
    ilon = np.clip(np.searchsorted(glon, lon), 0, len(glon) - 1)
    if ilat > 0 and abs(lat - glat[ilat - 1]) < abs(lat - glat[ilat]):
        ilat -= 1
    if ilon > 0 and abs(lon - glon[ilon - 1]) < abs(lon - glon[ilon]):
        ilon -= 1
    code = int(lith[ilat, ilon])
    return LITHOLOGY_TABLE.get(code, GLACIAL_DIAMICTON)


def dutkiewicz_code_at(dutkiewicz: dict, lat: float, lon: float) -> int:
    if "lithology" not in dutkiewicz:
        return 0
    glat = dutkiewicz["lat"]
    glon = dutkiewicz["lon"]
    lith = dutkiewicz["lithology"]
    ilat = np.clip(np.searchsorted(glat, lat), 0, len(glat) - 1)
    ilon = np.clip(np.searchsorted(glon, lon), 0, len(glon) - 1)
    if ilat > 0 and abs(lat - glat[ilat - 1]) < abs(lat - glat[ilat]):
        ilat -= 1
    if ilon > 0 and abs(lon - glon[ilon - 1]) < abs(lon - glon[ilon]):
        ilon -= 1
    code = int(lith[ilat, ilon])
    if code < 1 or code > 13:
        return 0
    return code


def build_sediment_cylinder(dutkiewicz: dict, lat0: float, lon0: float,
                            nr: int, ntheta: int, dr: float) -> tuple:
    update_interval = max(1, int(5000.0 / dr))
    n_env = max(1, (nr + update_interval - 1) // update_interval)
    codes = np.zeros((n_env, ntheta), dtype=np.int16)
    if "lithology" not in dutkiewicz:
        return codes, update_interval
    bearings_rad = np.linspace(0, 2.0 * np.pi, ntheta, endpoint=False)
    glat = dutkiewicz["lat"]
    glon = dutkiewicz["lon"]
    lith = dutkiewicz["lithology"]
    for i_env in range(n_env):
        ir = i_env * update_interval
        r = (ir + 1) * dr
        delta = r / R_EARTH
        lat0_r = np.radians(lat0)
        t_lats = np.degrees(
            np.arcsin(np.sin(lat0_r) * np.cos(delta)
                      + np.cos(lat0_r) * np.sin(delta) * np.cos(bearings_rad)))
        t_lons = lon0 + np.degrees(
            np.arctan2(np.sin(bearings_rad) * np.sin(delta) * np.cos(lat0_r),
                       np.cos(delta) - np.sin(lat0_r) * np.sin(np.radians(t_lats))))
        for it in range(ntheta):
            codes[i_env, it] = dutkiewicz_code_at(
                dutkiewicz, t_lats[it], t_lons[it])
    return codes, update_interval


def bearing_floors(dutkiewicz: dict, lat0: float = CALVING_LAT,
                   lon0: float = CALVING_LON,
                   max_range_km: float = 200.0) -> dict:
    result = {}
    for b in range(0, 360, int(BEARING_STEP)):
        result[b] = dutkiewicz_floor_at(dutkiewicz, lat0, lon0)
    return result


def haversine_forward(lat0: float, lon0: float,
                      bearing_deg: float, range_m: float):
    delta = range_m / R_EARTH
    lat0_r = np.radians(lat0)
    bearing_r = np.radians(bearing_deg)
    lat_new = np.degrees(
        np.arcsin(np.sin(lat0_r) * np.cos(delta)
                  + np.cos(lat0_r) * np.sin(delta) * np.cos(bearing_r)))
    lon_new = lon0 + np.degrees(
        np.arctan2(np.sin(bearing_r) * np.sin(delta) * np.cos(lat0_r),
                   np.cos(delta) - np.sin(lat0_r) * np.sin(np.radians(lat_new))))
    return lat_new, lon_new


def haversine_grid(lat_2d, lon_2d, lat0, lon0):
    dlat = np.radians(lat_2d - lat0)
    dlon = np.radians(lon_2d - lon0)
    a = (np.sin(dlat / 2) ** 2
         + np.cos(np.radians(lat0))
         * np.cos(np.radians(lat_2d))
         * np.sin(dlon / 2) ** 2)
    return R_EARTH * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def _bilinear_2d(grid_lat, grid_lon, field_2d, query_lat, query_lon):
    ilat = np.clip(
        np.searchsorted(grid_lat, query_lat) - 1, 0, len(grid_lat) - 2)
    ilon = np.clip(
        np.searchsorted(grid_lon, query_lon) - 1, 0, len(grid_lon) - 2)
    dlat = grid_lat[ilat + 1] - grid_lat[ilat]
    dlon = grid_lon[ilon + 1] - grid_lon[ilon]
    dlat = dlat if abs(dlat) > 1e-12 else 1.0
    dlon = dlon if abs(dlon) > 1e-12 else 1.0
    t_lat = np.clip((query_lat - grid_lat[ilat]) / dlat, 0.0, 1.0)
    t_lon = np.clip((query_lon - grid_lon[ilon]) / dlon, 0.0, 1.0)
    v00 = field_2d[ilat, ilon]
    v01 = field_2d[ilat, ilon + 1]
    v10 = field_2d[ilat + 1, ilon]
    v11 = field_2d[ilat + 1, ilon + 1]
    return (v00 * (1 - t_lat) * (1 - t_lon)
            + v01 * (1 - t_lat) * t_lon
            + v10 * t_lat * (1 - t_lon)
            + v11 * t_lat * t_lon)


def bilinear_2d_vec(grid_lat, grid_lon, field_2d, query_lats, query_lons):
    lon_min = grid_lon[0]
    lon_max = grid_lon[-1]
    lon_span = lon_max - lon_min
    qlons = np.asarray(query_lons, dtype=np.float64)
    if lon_span > 350.0:
        qlons = np.where(qlons > lon_max, qlons - 360.0, qlons)
        qlons = np.where(qlons < lon_min, qlons + 360.0, qlons)
    qlats = np.asarray(query_lats, dtype=np.float64)
    ilat = np.clip(
        np.searchsorted(grid_lat, qlats) - 1, 0, len(grid_lat) - 2)
    ilon = np.clip(
        np.searchsorted(grid_lon, qlons) - 1, 0, len(grid_lon) - 2)
    dlat = grid_lat[ilat + 1] - grid_lat[ilat]
    dlon = grid_lon[ilon + 1] - grid_lon[ilon]
    dlat = np.where(np.abs(dlat) > 1e-12, dlat, 1.0)
    dlon = np.where(np.abs(dlon) > 1e-12, dlon, 1.0)
    t_lat = np.clip((qlats - grid_lat[ilat]) / dlat, 0.0, 1.0)
    t_lon = np.clip((qlons - grid_lon[ilon]) / dlon, 0.0, 1.0)
    v00 = field_2d[ilat, ilon]
    v01 = field_2d[ilat, ilon + 1]
    v10 = field_2d[ilat + 1, ilon]
    v11 = field_2d[ilat + 1, ilon + 1]
    return (v00 * (1 - t_lat) * (1 - t_lon)
            + v01 * (1 - t_lat) * t_lon
            + v10 * t_lat * (1 - t_lon)
            + v11 * t_lat * t_lon)
