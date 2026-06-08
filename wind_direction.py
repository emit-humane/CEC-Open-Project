"""
Wind direction retrieval from ERA5 reanalysis via Google Earth Engine.

ERA5-Land hourly 10-m wind U and V components are used as the wind direction
prior for CMOD5.N inversion (resolves the 180° ambiguity inherent in SAR).

Reference for ambiguity resolution:
    Lin H. et al. (2008). Wind direction ambiguity removal using ENVISAT ASAR
    data. Int. J. Remote Sensing.
"""

import os
import ee
import numpy as np
from datetime import datetime, timedelta
import logging

from config import ERA5_SETTINGS

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────
def _init_gee():
    project = os.environ.get("EE_PROJECT") or None
    try:
        ee.Initialize(project=project)
    except Exception:
        ee.Authenticate(); ee.Initialize(project=project)


# ──────────────────────────────────────────────────────────────────────────
def fetch_era5_wind_direction(date_str, min_lat, max_lat, min_lon, max_lon,
                               resolution_deg=0.1):
    """
    Retrieve ERA5 10-m wind direction for the given date and bounding box.

    Downloads U and V wind components and converts to meteorological direction
    (degrees from North, clockwise; FROM which the wind blows).

    Parameters
    ----------
    date_str        : str   – 'YYYY-MM-DD'
    min/max_lat/lon : float – Bounding box
    resolution_deg  : float – Output grid spacing [°]

    Returns
    -------
    dict with keys:
        'wind_dir_grid'   : ndarray (n_lat, n_lon) – direction [° from N, met convention]
        'wind_speed_grid' : ndarray (n_lat, n_lon) – ERA5 wind speed [m/s] (for comparison)
        'u_grid'          : ndarray – eastward component [m/s]
        'v_grid'          : ndarray – northward component [m/s]
        'lats'            : ndarray
        'lons'            : ndarray
    """
    _init_gee()

    target = datetime.strptime(date_str, "%Y-%m-%d")
    start  = target.strftime("%Y-%m-%d")
    end    = (target + timedelta(days=1)).strftime("%Y-%m-%d")

    aoi = ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat])

    logger.info(f"Fetching ERA5 wind on {date_str} …")

    era5 = (
        ee.ImageCollection(ERA5_SETTINGS["collection"])
          .filterDate(start, end)
          .select([ERA5_SETTINGS["u_band"], ERA5_SETTINGS["v_band"]])
          .mean()          # daily mean (average of hourly analyses)
    )

    u_img = era5.select(ERA5_SETTINGS["u_band"]).rename("u")
    v_img = era5.select(ERA5_SETTINGS["v_band"]).rename("v")

    combined = u_img.addBands(v_img)

    # ERA5-Land native resolution is ~0.1° ≈ 11 km at the equator
    scale_m = int(resolution_deg * 111_000)

    # getRegion is an ImageCollection method; wrap the single image.
    region_data = ee.ImageCollection([combined]).getRegion(aoi, scale_m).getInfo()

    if len(region_data) < 2:
        raise ValueError("ERA5 returned no data for the requested region/date.")

    headers = region_data[0]
    rows    = region_data[1:]

    lon_idx = headers.index("longitude")
    lat_idx = headers.index("latitude")
    u_idx   = headers.index("u")
    v_idx   = headers.index("v")

    lons_raw = sorted(set(r[lon_idx] for r in rows if r[lon_idx] is not None))
    lats_raw = sorted(set(r[lat_idx] for r in rows if r[lat_idx] is not None))
    lons = np.array(lons_raw)
    lats = np.array(lats_raw)

    n_lat, n_lon = len(lats), len(lons)
    u_grid = np.full((n_lat, n_lon), np.nan)
    v_grid = np.full((n_lat, n_lon), np.nan)

    lon_to_j = {lon: j for j, lon in enumerate(lons_raw)}
    lat_to_i = {lat: i for i, lat in enumerate(lats_raw)}

    for row in rows:
        lo = row[lon_idx]; la = row[lat_idx]
        if lo is None or la is None:
            continue
        i = lat_to_i.get(la); j = lon_to_j.get(lo)
        if i is not None and j is not None:
            if row[u_idx] is not None:
                u_grid[i, j] = row[u_idx]
                v_grid[i, j] = row[v_idx]

    # Convert U/V components → meteorological wind direction
    # met direction = direction FROM which wind blows = atan2(-u, -v) in degrees
    wind_dir = np.rad2deg(np.arctan2(-u_grid, -v_grid)) % 360.0
    wind_spd = np.sqrt(u_grid**2 + v_grid**2)

    logger.info(f"ERA5 wind grid shape: {n_lat}×{n_lon}, "
                f"speed range: [{np.nanmin(wind_spd):.1f}, {np.nanmax(wind_spd):.1f}] m/s")

    return {
        "wind_dir_grid":   wind_dir,
        "wind_speed_grid": wind_spd,
        "u_grid":          u_grid,
        "v_grid":          v_grid,
        "lats":            lats,
        "lons":            lons,
    }


# ──────────────────────────────────────────────────────────────────────────
def interpolate_direction_to_sar_grid(era5_dir_grid, era5_lats, era5_lons,
                                       sar_lats,  sar_lons):
    """
    Bilinear interpolation of ERA5 wind direction onto the SAR pixel grid.

    Wind direction requires special angle-aware interpolation to avoid
    artefacts at the 0/360° wrap-around boundary.

    Parameters
    ----------
    era5_dir_grid : ndarray (n_e_lat, n_e_lon) – direction [°]
    era5_lats, era5_lons : 1-D arrays
    sar_lats, sar_lons   : 1-D arrays (target grid)

    Returns
    -------
    dir_interp : ndarray on the SAR grid
    """
    from scipy.interpolate import RegularGridInterpolator

    # Decompose to sin/cos to avoid wrap-around artefacts
    sin_d = np.sin(np.deg2rad(era5_dir_grid))
    cos_d = np.cos(np.deg2rad(era5_dir_grid))

    rgi_sin = RegularGridInterpolator((era5_lats, era5_lons), sin_d,
                                       method="linear", bounds_error=False,
                                       fill_value=np.nan)
    rgi_cos = RegularGridInterpolator((era5_lats, era5_lons), cos_d,
                                       method="linear", bounds_error=False,
                                       fill_value=np.nan)

    lon_m, lat_m = np.meshgrid(sar_lons, sar_lats)
    pts = np.column_stack([lat_m.ravel(), lon_m.ravel()])

    sin_i = rgi_sin(pts).reshape(len(sar_lats), len(sar_lons))
    cos_i = rgi_cos(pts).reshape(len(sar_lats), len(sar_lons))

    dir_interp = np.rad2deg(np.arctan2(sin_i, cos_i)) % 360.0
    return dir_interp
