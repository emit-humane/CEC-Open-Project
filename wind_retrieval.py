"""
End-to-end wind field retrieval pipeline.

Steps
-----
1. Fetch Sentinel-1 sigma0 + incidence angle  (sar_processor)
2. Fetch ERA5 wind direction as prior          (wind_direction)
3. Interpolate ERA5 direction onto SAR grid
4. Compute CMOD5.N azimuth angle φ
5. Invert CMOD5.N to get wind speed            (cmod5n)
6. Package results into a JSON-serialisable dict
"""

import numpy as np
import logging
from datetime import datetime

from sar_processor  import fetch_sentinel1_scene, regrid
from wind_direction import fetch_era5_wind_direction, interpolate_direction_to_sar_grid
from cmod5n import (
    retrieve_wind_speed_grid,
    compute_phi,
    wind_speed_dir_to_uv,
    sigma0_from_db,
)
from config import SENSOR_HEADINGS, CMOD_SETTINGS

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────
class WindFieldRetriever:
    """
    Orchestrates the full SAR → wind field retrieval pipeline.

    Usage
    -----
    retriever = WindFieldRetriever()
    result = retriever.get_wind_field(
        date="2024-01-15",
        bounds=(8.0, 13.5, 77.5, 81.5),
        resolution=0.1,
    )
    """

    def get_wind_field(self, date, bounds, resolution=0.1, days_window=3,
                       use_dl_direction=None):
        """
        Retrieve ocean wind field vectors for a given date and bounding box.

        Parameters
        ----------
        date             : str   – 'YYYY-MM-DD'
        bounds           : tuple – (min_lat, max_lat, min_lon, max_lon)
        resolution       : float – Output grid spacing [°]
        days_window      : int   – ±N days to search for Sentinel-1 scenes
        use_dl_direction : bool|None – Override the wind-direction source.
                           None = server default (config/env); True = ResNet
                           SAR-derived; False = ERA5 prior.

        Returns
        -------
        dict (JSON-serialisable) with 'metadata' and 'grid' sub-dicts.
        """
        min_lat, max_lat, min_lon, max_lon = bounds

        # ── Step 1: Sentinel-1 sigma0 ─────────────────────────────────────
        logger.info("Step 1/4 – Fetching Sentinel-1 sigma0 …")
        sar = fetch_sentinel1_scene(
            date_str=date,
            min_lat=min_lat, max_lat=max_lat,
            min_lon=min_lon, max_lon=max_lon,
            days_window=days_window,
        )

        # ── Step 2: ERA5 wind direction ───────────────────────────────────
        logger.info("Step 2/4 – Fetching ERA5 wind direction …")
        era5 = fetch_era5_wind_direction(
            date_str=sar["date"],          # use actual SAR acquisition date
            min_lat=min_lat, max_lat=max_lat,
            min_lon=min_lon, max_lon=max_lon,
            resolution_deg=resolution,
        )

        # ── Step 3: Wind direction on the SAR grid ───────────────────────
        # Default: ERA5 prior. Optional: SAR-derived direction from the ResNet
        # (Zanchetta & Zecchetto 2020), with ERA5 used only to resolve the
        # 180° ambiguity. Controlled by DL_DIRECTION_SETTINGS / USE_DL_DIRECTION.
        wind_dir_sar = self._wind_direction(
            date=sar["date"], bounds=bounds, era5=era5,
            target_lats=sar["lats"], target_lons=sar["lons"],
            use_dl_direction=use_dl_direction,
        )

        # ── Step 4: CMOD5.N inversion ─────────────────────────────────────
        logger.info("Step 4/4 – Inverting CMOD5.N to retrieve wind speed …")

        # Determine sensor heading from orbit pass
        orbit = sar["orbit_pass"].upper()
        sensor_heading = SENSOR_HEADINGS.get(orbit.lower(), SENSOR_HEADINGS["descending"])

        # Compute CMOD5.N azimuth angle φ at each grid point
        phi_grid = compute_phi(wind_dir_sar, sensor_heading_deg=sensor_heading)

        # CMOD5.N inversion → wind speed (with empirical sigma0 bias correction)
        wind_speed = retrieve_wind_speed_grid(
            sar["sigma0_lin_grid"],
            phi_grid,
            sar["incidence_grid"],
            bias_correction_ms=CMOD_SETTINGS.get("bias_correction_ms", 0.0),
            v_min=CMOD_SETTINGS.get("v_min_ms", 0.2),
        )

        # ── Post-processing ───────────────────────────────────────────────
        # Output direction = the same field used for the inversion (ERA5 prior
        # or SAR-derived ResNet direction).
        wind_dir_out = wind_dir_sar

        # Compute U/V components
        u_grid, v_grid = wind_speed_dir_to_uv(wind_speed, wind_dir_out)

        # ── Regrid to user-requested resolution ──────────────────────────
        # Auto-zoom the output grid to where the scene actually has ocean
        # data (footprint ∩ AOI ∩ ocean), clamped to the requested bounds.
        # This keeps the result focused on real coverage instead of a mostly
        # empty box spanning the full request.
        data_lats = sar["lats"]
        data_lons = sar["lons"]
        out_min_lat = max(min_lat, float(np.nanmin(data_lats)))
        out_max_lat = min(max_lat, float(np.nanmax(data_lats)))
        out_min_lon = max(min_lon, float(np.nanmin(data_lons)))
        out_max_lon = min(max_lon, float(np.nanmax(data_lons)))
        target_lats = np.arange(out_min_lat, out_max_lat, resolution)
        target_lons = np.arange(out_min_lon, out_max_lon, resolution)

        ws_out  = regrid(wind_speed,  sar["lats"], sar["lons"], target_lats, target_lons)
        wd_out  = interpolate_direction_to_sar_grid(
            wind_dir_out, sar["lats"], sar["lons"], target_lats, target_lons)
        u_out   = regrid(u_grid, sar["lats"], sar["lons"], target_lats, target_lons)
        v_out   = regrid(v_grid, sar["lats"], sar["lons"], target_lats, target_lons)

        # ── Build output ──────────────────────────────────────────────────
        result = self._build_response(
            date=sar["date"],
            scene_id=sar["scene_id"],
            orbit_pass=orbit,
            bounds=bounds,
            resolution=resolution,
            lats=target_lats,
            lons=target_lons,
            wind_speed=ws_out,
            wind_dir=wd_out,
            u=u_out,
            v=v_out,
            era5_speed=regrid(
                era5["wind_speed_grid"], era5["lats"], era5["lons"],
                target_lats, target_lons,
            ),
        )

        return result

    # ── helpers ─────────────────────────────────────────────────────────
    @staticmethod
    def _wind_direction(date, bounds, era5, target_lats, target_lons,
                        use_dl_direction=None):
        """Return wind direction on the target grid.

        Uses the ResNet SAR-derived direction when enabled and a trained model
        is available; otherwise falls back to the ERA5 prior. The per-request
        *use_dl_direction* overrides the server default when not None. Any DL
        failure degrades gracefully to ERA5.
        """
        from config import DL_DIRECTION_SETTINGS
        enabled = (DL_DIRECTION_SETTINGS.get("enabled")
                   if use_dl_direction is None else bool(use_dl_direction))
        if enabled:
            try:
                from wind_direction_dl import dl_direction_on_grid
                dl = dl_direction_on_grid(
                    date, bounds, target_lats, target_lons, era5,
                    model_path=DL_DIRECTION_SETTINGS["model_path"])
                if dl is not None:
                    logger.info("Step 3/4 – Wind direction from ResNet (SAR-derived).")
                    return dl
                logger.info("Step 3/4 – ResNet unavailable; using ERA5 prior.")
            except Exception as exc:  # never let DL break the pipeline
                logger.warning("DL direction failed (%s); using ERA5 prior.", exc)
        else:
            logger.info("Step 3/4 – Interpolating ERA5 direction onto SAR grid …")
        return interpolate_direction_to_sar_grid(
            era5["wind_dir_grid"], era5["lats"], era5["lons"],
            target_lats, target_lons)

    @staticmethod
    def _build_response(date, scene_id, orbit_pass, bounds, resolution,
                        lats, lons, wind_speed, wind_dir, u, v, era5_speed):
        """Pack all outputs into a clean JSON-serialisable dict."""

        def _clean(arr):
            """Replace NaN with None for JSON serialisation."""
            return np.where(np.isfinite(arr), arr, None).tolist()

        valid = np.isfinite(wind_speed)
        stats = {
            "mean_wind_speed_ms": float(np.nanmean(wind_speed)) if valid.any() else None,
            "max_wind_speed_ms":  float(np.nanmax(wind_speed))  if valid.any() else None,
            "min_wind_speed_ms":  float(np.nanmin(wind_speed))  if valid.any() else None,
            "valid_pixels":       int(valid.sum()),
            "total_pixels":       int(wind_speed.size),
        }

        return {
            "metadata": {
                "sentinel1_scene": scene_id,
                "acquisition_date": date,
                "orbit_pass": orbit_pass,
                "bounds": {
                    "min_lat": bounds[0], "max_lat": bounds[1],
                    "min_lon": bounds[2], "max_lon": bounds[3],
                },
                "grid_resolution_deg": resolution,
                "wind_direction_source": "ERA5-Land 10m winds (ECMWF via GEE)",
                "wind_speed_method": "CMOD5.N GMF inversion (VV polarisation)",
                "statistics": stats,
            },
            "grid": {
                "lats": lats.tolist(),
                "lons": lons.tolist(),
                "wind_speed_ms":      _clean(wind_speed),
                "wind_direction_deg": _clean(wind_dir),
                "u_ms":               _clean(u),
                "v_ms":               _clean(v),
                "era5_wind_speed_ms": _clean(era5_speed),
            },
        }


# ──────────────────────────────────────────────────────────────────────────
# Synthetic data generator – lets the API run WITHOUT GEE for testing
# ──────────────────────────────────────────────────────────────────────────
class SyntheticWindFieldRetriever:
    """
    Generates physically-plausible synthetic wind fields for testing/demo.

    Uses the CMOD5.N forward model with a spatially-varying "true" wind field,
    then inverts to verify the retrieval pipeline end-to-end.
    """

    def get_wind_field(self, date, bounds, resolution=0.1, days_window=3,
                       use_dl_direction=None):
        # use_dl_direction is ignored in synthetic mode (no real SAR to infer from)
        from cmod5n import cmod5n_forward, cmod5n_inverse

        min_lat, max_lat, min_lon, max_lon = bounds
        lats = np.arange(min_lat, max_lat, resolution)
        lons = np.arange(min_lon, max_lon, resolution)
        lon_m, lat_m = np.meshgrid(lons, lats)

        # Synthetic wind: speeds 4-12 m/s, direction varies spatially
        seed = abs(hash(date)) % 42
        rng  = np.random.default_rng(seed)

        true_speed = 6.0 + 4.0 * np.sin(
            2 * np.pi * (lat_m - min_lat) / (max_lat - min_lat)
        ) + rng.normal(0, 0.5, lat_m.shape)
        true_speed = np.clip(true_speed, 1.0, 20.0)

        true_dir = 225.0 + 30.0 * np.cos(
            2 * np.pi * (lon_m - min_lon) / (max_lon - min_lon)
        ) + rng.normal(0, 5.0, lon_m.shape)
        true_dir = true_dir % 360.0

        inc_angle = 35.0 + 5.0 * np.linspace(0, 1, len(lons))
        inc_grid  = np.tile(inc_angle, (len(lats), 1))

        sensor_heading = SENSOR_HEADINGS["descending"]
        phi_true = compute_phi(true_dir, sensor_heading_deg=sensor_heading)

        # Simulate SAR sigma0 via forward CMOD5.N + add 2 % noise
        sigma0_sim = cmod5n_forward(true_speed, phi_true, inc_grid)
        sigma0_sim *= (1 + rng.normal(0, 0.02, sigma0_sim.shape))
        sigma0_sim  = np.maximum(sigma0_sim, 1e-8)

        # Retrieve wind speed using the ERA5 direction (= true direction here)
        wind_speed = retrieve_wind_speed_grid(sigma0_sim, phi_true, inc_grid)
        u, v = wind_speed_dir_to_uv(wind_speed, true_dir)

        return self._build_response(
            date=date, lats=lats, lons=lons, bounds=bounds,
            resolution=resolution,
            wind_speed=wind_speed, wind_dir=true_dir,
            u=u, v=v, era5_speed=true_speed * 0.98,
        )

    @staticmethod
    def _build_response(date, lats, lons, bounds, resolution,
                        wind_speed, wind_dir, u, v, era5_speed):
        def _clean(arr):
            return np.where(np.isfinite(arr), arr, None).tolist()

        valid = np.isfinite(wind_speed)
        stats = {
            "mean_wind_speed_ms": float(np.nanmean(wind_speed)) if valid.any() else None,
            "max_wind_speed_ms":  float(np.nanmax(wind_speed))  if valid.any() else None,
            "min_wind_speed_ms":  float(np.nanmin(wind_speed))  if valid.any() else None,
            "valid_pixels":       int(valid.sum()),
            "total_pixels":       int(wind_speed.size),
        }
        return {
            "metadata": {
                "sentinel1_scene": "SYNTHETIC_S1A_IW_GRDH",
                "acquisition_date": date,
                "orbit_pass": "DESCENDING",
                "bounds": {
                    "min_lat": bounds[0], "max_lat": bounds[1],
                    "min_lon": bounds[2], "max_lon": bounds[3],
                },
                "grid_resolution_deg": resolution,
                "wind_direction_source": "SYNTHETIC (for testing)",
                "wind_speed_method": "CMOD5.N GMF inversion (synthetic sigma0)",
                "statistics": stats,
            },
            "grid": {
                "lats": lats.tolist(),
                "lons": lons.tolist(),
                "wind_speed_ms":      _clean(wind_speed),
                "wind_direction_deg": _clean(wind_dir),
                "u_ms":               _clean(u),
                "v_ms":               _clean(v),
                "era5_wind_speed_ms": _clean(era5_speed),
            },
        }
