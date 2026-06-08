"""
Sentinel-1 SAR data fetching and preprocessing via Google Earth Engine (GEE).

Pipeline
--------
1. Search for the closest Sentinel-1 IW GRD scene within ±days_window of
   the requested date.
2. Apply a Refined Lee speckle filter (approximated with a boxcar on GEE).
3. Extract sigma0 (VV, linear) and incidence angle on a regular grid.
4. Return numpy arrays ready for CMOD5.N inversion.
"""

import os
import ee
import numpy as np
from datetime import datetime, timedelta
import logging

from config import S1_SETTINGS, GEE_SETTINGS

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────
def _init_gee():
    """Initialize GEE (silent if already initialised).

    Uses the EE_PROJECT environment variable as the Cloud project, which is
    required by recent versions of earthengine-api. Falls back to the
    account default if EE_PROJECT is not set.
    """
    project = os.environ.get("EE_PROJECT") or None
    try:
        ee.Initialize(project=project)
    except Exception:
        try:
            ee.Authenticate()
            ee.Initialize(project=project)
        except Exception as exc:
            raise RuntimeError(
                "Could not initialise Google Earth Engine. "
                "Run 'earthengine authenticate' and set EE_PROJECT to your "
                "registered Cloud project ID, then retry."
            ) from exc


# ──────────────────────────────────────────────────────────────────────────
def _bounds_to_geometry(min_lat, max_lat, min_lon, max_lon):
    return ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat])


# ──────────────────────────────────────────────────────────────────────────
def _ocean_mask():
    """Boolean mask that is 1 over open water, 0 over land.

    Uses ETOPO1 surface elevation (< 0 m ⇒ below sea level ⇒ ocean). CMOD5.N
    is only physically valid over water, so land pixels must be removed before
    inversion — otherwise high land backscatter is misread as strong wind.
    """
    elev = ee.Image("NOAA/NGDC/ETOPO1").select("ice_surface")
    return elev.lt(0)


# ──────────────────────────────────────────────────────────────────────────
def _trim_swath_edges(grids, n_pixels=5):
    """Erode the shared valid-data mask by *n_pixels* to drop border artifacts.

    Parameters
    ----------
    grids    : list[ndarray] – 2D arrays that share the same NaN footprint
                               (sigma0_db, sigma0_lin, incidence).
    n_pixels : int           – erosion radius in grid cells (~ km at 1 km scale).

    Returns
    -------
    list[ndarray] – same arrays with the eroded border set to NaN.
    """
    if n_pixels <= 0:
        return grids
    from scipy import ndimage

    valid  = np.isfinite(grids[0])
    eroded = ndimage.binary_erosion(valid, iterations=n_pixels)
    out = []
    for g in grids:
        h = g.copy()
        h[~eroded] = np.nan
        out.append(h)
    return out


# ──────────────────────────────────────────────────────────────────────────
def _apply_speckle_filter(image, kernel_size=7):
    """
    Apply a boxcar (mean) speckle filter to reduce SAR speckle noise.
    
    A Refined Lee or Gamma-MAP filter would be more rigorous; this mean 
    filter is a practical approximation within GEE constraints.
    
    Parameters
    ----------
    image : ee.Image  – Sentinel-1 image in dB scale (VV band)
    kernel_size : int – side length of the square averaging kernel (pixels)
    """
    kernel = ee.Kernel.square(kernel_size // 2, units='pixels', normalize=True)
    return image.convolve(kernel)


# ──────────────────────────────────────────────────────────────────────────
def _db_to_linear(image_db):
    """Convert sigma0 from dB to linear power scale: σ = 10^(dB/10)."""
    return ee.Image(10.0).pow(image_db.divide(10.0))


# ──────────────────────────────────────────────────────────────────────────
def fetch_sentinel1_scene(date_str, min_lat, max_lat, min_lon, max_lon,
                           days_window=3, orbit_pass="DESCENDING"):
    """
    Fetch and preprocess the most cloud-free Sentinel-1 IW GRD scene closest
    to *date_str* within the specified bounding box.

    Parameters
    ----------
    date_str    : str   – Target date 'YYYY-MM-DD'
    min_lat, max_lat, min_lon, max_lon : float – Bounding box
    days_window : int   – Search ±N days around the target date
    orbit_pass  : str   – 'ASCENDING' or 'DESCENDING'

    Returns
    -------
    dict with keys:
        'scene_id'       : str   – GEE asset ID of the selected scene
        'date'           : str   – Actual acquisition date
        'orbit_pass'     : str
        'sigma0_db_grid' : ndarray (n_lat, n_lon) – sigma0 in dB (smoothed)
        'sigma0_lin_grid': ndarray (n_lat, n_lon) – sigma0 linear scale
        'incidence_grid' : ndarray (n_lat, n_lon) – incidence angle [°]
        'lats'           : ndarray (n_lat,)
        'lons'           : ndarray (n_lon,)
    """
    _init_gee()

    target = datetime.strptime(date_str, "%Y-%m-%d")
    start  = (target - timedelta(days=days_window)).strftime("%Y-%m-%d")
    end    = (target + timedelta(days=days_window + 1)).strftime("%Y-%m-%d")

    aoi = _bounds_to_geometry(min_lat, max_lat, min_lon, max_lon)

    logger.info(f"Searching Sentinel-1 IW GRD ({orbit_pass}) "
                f"from {start} to {end} over [{min_lat},{max_lat},{min_lon},{max_lon}]")

    # ── Search collection ────────────────────────────────────────────────
    collection = (
        ee.ImageCollection(S1_SETTINGS["collection"])
          .filterDate(start, end)
          .filterBounds(aoi)
          .filter(ee.Filter.eq("instrumentMode",   S1_SETTINGS["instrument_mode"]))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation",
                                         S1_SETTINGS["polarisation"]))
          .filter(ee.Filter.eq("orbitProperties_pass", orbit_pass))
    )

    count = collection.size().getInfo()
    if count == 0:
        # Try without orbit-pass constraint
        logger.warning(f"No {orbit_pass} scenes found; retrying without orbit filter.")
        collection = (
            ee.ImageCollection(S1_SETTINGS["collection"])
              .filterDate(start, end)
              .filterBounds(aoi)
              .filter(ee.Filter.eq("instrumentMode", S1_SETTINGS["instrument_mode"]))
              .filter(ee.Filter.listContains("transmitterReceiverPolarisation",
                                             S1_SETTINGS["polarisation"]))
        )
        count = collection.size().getInfo()
        if count == 0:
            raise ValueError(
                f"No Sentinel-1 IW GRD VV scenes found within ±{days_window} days "
                f"of {date_str} over the requested area."
            )

    # ── Select scene closest to target date ─────────────────────────────
    # Sort by absolute time difference from the target date
    target_millis = target.timestamp() * 1000

    def add_diff(img):
        t_diff = ee.Number(img.date().millis()).subtract(target_millis).abs()
        return img.set("time_diff", t_diff)

    sorted_coll = collection.map(add_diff).sort("time_diff")
    image = ee.Image(sorted_coll.first())

    scene_id   = image.id().getInfo()
    acq_date   = image.date().format("YYYY-MM-dd").getInfo()
    orb_pass   = image.get("orbitProperties_pass").getInfo()

    logger.info(f"Selected scene: {scene_id}  |  Date: {acq_date}  |  Orbit: {orb_pass}")

    # ── Preprocessing ────────────────────────────────────────────────────
    vv_raw = image.select(S1_SETTINGS["polarisation"])                   # dB
    vv_smooth = _apply_speckle_filter(vv_raw, S1_SETTINGS["speckle_filter_size"])
    vv_linear = _db_to_linear(vv_smooth)

    # Incidence angle band: 'angle' band present in Sentinel-1 GRD collection
    inc_band = image.select("angle")

    # ── Export to numpy via getRegion ─────────────────────────────────────
    combined = vv_smooth.rename("sigma0_db") \
                        .addBands(vv_linear.rename("sigma0_lin")) \
                        .addBands(inc_band.rename("incidence"))

    # ── Land masking ─────────────────────────────────────────────────────
    # Drop land pixels: CMOD5.N is only valid over water. Masked pixels come
    # back as None from getRegion and are turned into NaN below.
    combined = combined.updateMask(_ocean_mask())

    # ── Restrict sampling to the scene's actual footprint ────────────────
    # A single IW pass is a ~250 km swath, far smaller than a typical AOI.
    # Sampling only footprint ∩ AOI avoids a grid that is mostly empty.
    footprint = image.geometry()
    region = aoi.intersection(footprint, ee.ErrorMargin(1000))

    scale_m = GEE_SETTINGS["default_scale_m"]   # 1 km processing resolution
    # getRegion is an ImageCollection method; wrap the single image so we can
    # pull a (longitude, latitude, band...) table over the region.
    region_data = ee.ImageCollection([combined]).getRegion(region, scale_m).getInfo()

    # region_data[0]  = ['longitude','latitude','time','sigma0_db','sigma0_lin','incidence']
    # region_data[1:] = data rows
    if len(region_data) < 2:
        raise ValueError("GEE returned no pixel data for the requested area.")

    headers = region_data[0]   # column names
    rows    = region_data[1:]  # data rows (may contain None values)

    lon_idx = headers.index("longitude")
    lat_idx = headers.index("latitude")
    s0db_idx = headers.index("sigma0_db")
    s0ln_idx = headers.index("sigma0_lin")
    inc_idx  = headers.index("incidence")

    lons_raw = sorted(set(r[lon_idx] for r in rows if r[lon_idx] is not None))
    lats_raw = sorted(set(r[lat_idx] for r in rows if r[lat_idx] is not None))
    lons = np.array(lons_raw)
    lats = np.array(lats_raw)

    n_lat, n_lon = len(lats), len(lons)
    sigma0_db  = np.full((n_lat, n_lon), np.nan)
    sigma0_lin = np.full((n_lat, n_lon), np.nan)
    incidence  = np.full((n_lat, n_lon), np.nan)

    lon_to_j = {lon: j for j, lon in enumerate(lons_raw)}
    lat_to_i = {lat: i for i, lat in enumerate(lats_raw)}

    for row in rows:
        lo = row[lon_idx]
        la = row[lat_idx]
        if lo is None or la is None:
            continue
        i = lat_to_i.get(la)
        j = lon_to_j.get(lo)
        if i is not None and j is not None:
            if row[s0db_idx] is not None:
                sigma0_db[i, j]  = row[s0db_idx]
                sigma0_lin[i, j] = row[s0ln_idx]
                incidence[i, j]  = row[inc_idx]

    # ── Trim swath edges ─────────────────────────────────────────────────
    # The first/last few pixels along the swath border carry edge artifacts
    # (border-noise residue, range-edge antenna-pattern roll-off) that inflate
    # sigma0 and corrupt the retrieval. Erode the valid mask to drop them.
    sigma0_db, sigma0_lin, incidence = _trim_swath_edges(
        [sigma0_db, sigma0_lin, incidence],
        n_pixels=S1_SETTINGS.get("edge_trim_pixels", 5),
    )

    logger.info(f"SAR grid shape: {n_lat}×{n_lon}, "
                f"valid px after edge trim: {int(np.isfinite(sigma0_db).sum())}, "
                f"sigma0 range: [{np.nanmin(sigma0_db):.1f}, "
                f"{np.nanmax(sigma0_db):.1f}] dB")

    return {
        "scene_id":        scene_id,
        "date":            acq_date,
        "orbit_pass":      orb_pass,
        "sigma0_db_grid":  sigma0_db,
        "sigma0_lin_grid": sigma0_lin,
        "incidence_grid":  incidence,
        "lats":            lats,
        "lons":            lons,
    }


# ──────────────────────────────────────────────────────────────────────────
def fetch_sigma0_highres(date_str, bounds, scale_m=100, days_window=10,
                         orbit_pass="DESCENDING"):
    """Fetch an ocean-masked LINEAR sigma0 grid at high resolution (~100 m).

    Used by the deep-learning direction path (Zanchetta & Zecchetto 2020 work
    at 100 m), separate from the 1 km CMOD5.N speed grid. Returns
    (sigma0_lin, lats, lons) or (None, None, None) if no scene is found.
    """
    from datetime import datetime, timedelta
    _init_gee()
    target = datetime.strptime(date_str, "%Y-%m-%d")
    start = (target - timedelta(days=days_window)).strftime("%Y-%m-%d")
    end = (target + timedelta(days=days_window + 1)).strftime("%Y-%m-%d")
    min_lat, max_lat, min_lon, max_lon = bounds
    aoi = _bounds_to_geometry(min_lat, max_lat, min_lon, max_lon)

    coll = (ee.ImageCollection(S1_SETTINGS["collection"])
            .filterDate(start, end).filterBounds(aoi)
            .filter(ee.Filter.eq("instrumentMode", S1_SETTINGS["instrument_mode"]))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation",
                                            S1_SETTINGS["polarisation"]))
            .filter(ee.Filter.eq("orbitProperties_pass", orbit_pass)))
    if coll.size().getInfo() == 0:
        return None, None, None

    img = ee.Image(coll.sort("system:time_start").first())
    lin = _db_to_linear(img.select(S1_SETTINGS["polarisation"])).updateMask(_ocean_mask())
    region = aoi.intersection(img.geometry(), ee.ErrorMargin(scale_m))
    data = ee.ImageCollection([lin.rename("s0")]).getRegion(region, scale_m).getInfo()
    if len(data) < 2:
        return None, None, None

    hdr = data[0]; rows = data[1:]
    li, la, si = hdr.index("longitude"), hdr.index("latitude"), hdr.index("s0")
    lons = sorted({r[li] for r in rows if r[li] is not None})
    lats = sorted({r[la] for r in rows if r[la] is not None})
    lon_to_j = {v: j for j, v in enumerate(lons)}
    lat_to_i = {v: i for i, v in enumerate(lats)}
    grid = np.full((len(lats), len(lons)), np.nan)
    for r in rows:
        if r[li] is None or r[la] is None or r[si] is None:
            continue
        grid[lat_to_i[r[la]], lon_to_j[r[li]]] = r[si]
    return grid, np.array(lats), np.array(lons)


# ──────────────────────────────────────────────────────────────────────────
def regrid(source_grid, source_lats, source_lons, target_lats, target_lons):
    """
    Interpolate *source_grid* onto a new (target) lat-lon grid.

    When the source is fully populated, a fast bilinear RegularGridInterpolator
    is used. When the source contains NaNs (e.g. masked land or a narrow SAR
    swath on a rectangular grid), bilinear interpolation would propagate NaN to
    every cell touching a gap and wipe out the field. In that case we fall back
    to scattered linear interpolation over the *valid* points only, which fills
    the convex hull of real data and leaves the rest NaN — no wild extrapolation
    over areas the scene never observed.
    """
    from scipy.interpolate import RegularGridInterpolator, griddata

    lon_m, lat_m = np.meshgrid(target_lons, target_lats)
    finite = np.isfinite(source_grid)

    if finite.all():
        rgi = RegularGridInterpolator(
            (source_lats, source_lons), source_grid,
            method="linear", bounds_error=False, fill_value=np.nan
        )
        return rgi((lat_m, lon_m))

    if finite.sum() < 4:
        return np.full(lon_m.shape, np.nan)

    slon_m, slat_m = np.meshgrid(source_lons, source_lats)
    pts  = np.column_stack([slat_m[finite], slon_m[finite]])
    vals = source_grid[finite]
    return griddata(pts, vals, (lat_m, lon_m), method="linear")
