"""
Build a training dataset for the ResNet wind-direction model.

For each (date, area) it fetches a Sentinel-1 IW GRD VV scene at ~100 m via
GEE, fetches the co-located ERA5 10-m wind direction (the label), partitions
the scene into 49x49 tiles (~5 km), discards tiles with >25% land, augments
(8 dihedral variants with consistent angle transforms), and saves an .npz of
(tiles, theta_deg) ready for train_wind_direction.py.

Faithful to Zanchetta & Zecchetto (2020), Sec. 2-3.

Usage
-----
    set EE_PROJECT=cec-open-project
    python build_dl_dataset.py            # uses the SCENES list below

This is the data-preparation stage and requires GEE auth. It is intentionally
separate from inference so the model can be retrained on more scenes later.
"""

import os
import numpy as np
import logging

from sar_processor import fetch_sigma0_highres
from wind_direction import fetch_era5_wind_direction
from wind_direction_dl import TILE, tile_image, augment, standardize

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# (date, min_lat, max_lat, min_lon, max_lon) -- spread across both coasts and
# all seasons for a stronger, better-generalising model. The paper used 15
# scenes augmented to ~467k tiles. Sub-boxes with no Sentinel-1 coverage on a
# given date are skipped automatically (±10-day search window per scene).
SCENES = [
    # ── Gujarat / Arabian Sea (descending) ───────────────────────────────
    ("2023-01-12", 19.0, 21.0, 67.0, 69.0),   # winter monsoon
    ("2023-03-18", 20.5, 22.0, 68.5, 70.0),   # pre-monsoon, Saurashtra offshore
    ("2023-06-15", 19.0, 20.5, 67.5, 69.0),   # SW monsoon onset
    ("2023-09-15", 20.5, 22.0, 69.0, 70.5),   # SW monsoon, Gulf of Kutch approach
    ("2023-11-15", 19.0, 21.0, 67.0, 69.0),   # post-monsoon (verified)
    ("2023-12-15", 20.0, 21.5, 68.0, 69.5),   # winter
    # ── Tamil Nadu / Bay of Bengal (descending) ──────────────────────────
    ("2023-02-14",  9.5, 11.0, 79.9, 81.0),   # NE-monsoon tail, Nagapattinam
    ("2023-04-15", 11.0, 12.5, 80.0, 81.0),   # pre-monsoon, Pondicherry
    ("2023-07-20", 12.0, 13.5, 80.3, 81.3),   # SW monsoon, Chennai offshore
    ("2023-10-15", 11.0, 12.5, 80.0, 81.0),   # NE-monsoon onset, Pondicherry
    ("2023-11-15",  9.5, 11.0, 79.9, 81.0),   # NE monsoon (verified)
    ("2023-12-20", 12.0, 13.5, 80.3, 81.3),   # winter, Chennai offshore
]

SCALE_M = 100          # 100 m pixels (paper down-samples to 100 m)
SUBBOX_DEG = 0.4       # fetch in ~0.4° chunks so getRegion stays < 1M elements
OUT_PATH = os.path.join(os.path.dirname(__file__), "dl_dataset.npz")


def _subboxes(bounds, step=SUBBOX_DEG):
    """Split a bounding box into <=step-deg sub-boxes.

    At 100 m, a single ~2° box is ~4.8M pixels -- far over Earth Engine's
    getRegion limit (~1.05M elements). ~0.4° sub-boxes (~440x440 px) stay
    comfortably under it. Tiles are collected per sub-box, so no stitching
    is needed.
    """
    min_lat, max_lat, min_lon, max_lon = bounds
    la = min_lat
    while la < max_lat - 1e-9:
        lo = min_lon
        while lo < max_lon - 1e-9:
            yield (round(la, 4), round(min(la + step, max_lat), 4),
                   round(lo, 4), round(min(lo + step, max_lon), 4))
            lo += step
        la += step


def main():
    from scipy.interpolate import RegularGridInterpolator
    X, Y = [], []
    for date_str, *bounds in SCENES:
        bounds = tuple(bounds)
        logger.info("Scene %s %s", date_str, list(bounds))
        # ERA5 direction for the whole scene (coarse, one cheap call) -> labels
        era5 = fetch_era5_wind_direction(date_str, *bounds, resolution_deg=0.1)
        rgi = RegularGridInterpolator(
            (era5["lats"], era5["lons"]), era5["wind_dir_grid"],
            method="nearest", bounds_error=False, fill_value=np.nan)

        for sb in _subboxes(bounds):
            sigma0, lats, lons = fetch_sigma0_highres(date_str, sb, scale_m=SCALE_M)
            if sigma0 is None:
                continue
            tiles, centers = tile_image(sigma0)
            kept = 0
            for tile, (ri, ci) in zip(tiles, centers):
                theta = float(rgi((lats[ri], lons[ci])))
                if not np.isfinite(theta):
                    continue
                for aug_tile, aug_theta in augment(tile, theta):
                    X.append(standardize(aug_tile)); Y.append(np.deg2rad(aug_theta))
                kept += 1
            if kept:
                logger.info("  subbox %s -> %d tiles (running total %d)",
                            sb, kept, len(X) // 8)
    if not X:
        logger.error("No tiles collected -- check GEE coverage / EE_PROJECT "
                     "(in Git Bash use:  export EE_PROJECT=your-project).")
        return
    X = np.stack(X).astype(np.float32)[..., None]
    Y = np.array(Y, np.float32)
    np.savez_compressed(OUT_PATH, X=X, theta=Y)
    logger.info("Saved %s : X=%s  theta=%s", OUT_PATH, X.shape, Y.shape)


if __name__ == "__main__":
    main()
