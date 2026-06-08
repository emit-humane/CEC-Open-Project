"""
Deep-learning wind-direction retrieval from Sentinel-1 SAR (ResNet).

Implements the method of:
    Zanchetta, A. & Zecchetto, S. (2020). "Wind direction retrieval from
    Sentinel-1 SAR images using ResNet." Remote Sensing of Environment,
    253, 112233.  https://doi.org/10.1016/j.rse.2020.112233

The network (model "M64RN4") maps a 49x49 SAR sigma0 tile (~5 km at 100 m
pixels) to an *aliased* 10-m wind direction with a 180 deg ambiguity. Unlike
the operational pipeline -- which takes wind direction wholesale from ERA5 --
this estimates direction from the SAR backscatter pattern itself. ERA5 is then
used only to resolve the 180 deg ambiguity (a far weaker dependence).

This module is framework-faithful but ships UNTRAINED: training requires a
labelled multi-scene dataset and a GPU (see build_dl_dataset.py and
train_wind_direction.py). Until a model is trained, the pipeline falls back to
the ERA5 direction prior automatically.
"""

import os
import numpy as np

# ── Architecture / tiling constants (Zanchetta & Zecchetto 2020) ───────────
TILE          = 49        # pixels per tile side
TILE_PIXEL_M  = 100.0     # SAR is downsampled to 100 m pixels -> ~5 km tile
LAND_FRACTION_MAX = 0.25  # discard tiles with >25% land (paper Sec. 3)
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "m64rn4.keras")


# ───────────────────────────────────────────────────────────────────────────
# Loss & angle helpers
# ───────────────────────────────────────────────────────────────────────────
def aliasing_loss(y_true, y_pred):
    """L = 1 - cos^2(theta - theta_target) = sin^2(d), zero at d = 0 OR 180 deg.

    Angles are in radians. This is the exact loss from the paper: it makes the
    network agnostic to the 180 deg ambiguity inherent to SAR backscatter.
    """
    import tensorflow as tf
    d = y_pred - y_true
    return tf.reduce_mean(tf.square(tf.sin(d)))


def build_resnet(input_shape=(TILE, TILE, 1), channels=64, n_blocks=4):
    """Build the M64RN4 ResNet: 4 residual blocks (64 ch) + FC head.

    Each RNB block = two 3x3 conv layers (BN+ReLU) with a shortcut connection,
    followed by 2x2 max-pooling and BN. The head flattens to dense 512-128-32
    (each ReLU+BN) and a single linear unit for the aliased angle theta [rad].
    """
    import tensorflow as tf
    from tensorflow.keras import layers, Model

    def rnb(x, d):
        shortcut = x
        y = layers.Conv2D(d, 3, padding="same")(x)
        y = layers.BatchNormalization()(y)
        y = layers.ReLU()(y)
        y = layers.Conv2D(d, 3, padding="same")(y)
        y = layers.BatchNormalization()(y)
        if shortcut.shape[-1] != d:                       # match channels
            shortcut = layers.Conv2D(d, 1, padding="same")(shortcut)
        y = layers.add([y, shortcut])
        y = layers.ReLU()(y)
        y = layers.MaxPool2D(2)(y)
        y = layers.BatchNormalization()(y)
        return y

    inp = layers.Input(shape=input_shape)
    x = inp
    for _ in range(n_blocks):
        x = rnb(x, channels)
    x = layers.Flatten()(x)
    for units in (512, 128, 32):
        x = layers.Dense(units)(x)
        x = layers.ReLU()(x)
        x = layers.BatchNormalization()(x)
    out = layers.Dense(1, name="aliased_theta_rad")(x)
    return Model(inp, out, name="M%dRN%d" % (channels, n_blocks))


# ───────────────────────────────────────────────────────────────────────────
# Tiling & standardisation
# ───────────────────────────────────────────────────────────────────────────
def standardize(tile):
    """Per-tile z-score standardisation (paper Sec. 3.1)."""
    t = np.asarray(tile, dtype=np.float32)
    mu, sd = np.nanmean(t), np.nanstd(t)
    if not np.isfinite(sd) or sd < 1e-6:
        return np.zeros_like(t)
    return (t - mu) / sd


def tile_image(sigma0, stride=TILE):
    """Partition a 2-D sigma0 image into non-overlapping 49x49 tiles.

    Returns (tiles, centers) where tiles is (N, 49, 49) standardised and
    centers is (N, 2) of (row, col) tile-centre indices in the source image.
    """
    H, W = sigma0.shape
    tiles, centers = [], []
    for i in range(0, H - TILE + 1, stride):
        for j in range(0, W - TILE + 1, stride):
            patch = sigma0[i:i + TILE, j:j + TILE]
            if np.isfinite(patch).mean() < (1.0 - LAND_FRACTION_MAX):
                continue                                  # too much land/NaN
            tiles.append(standardize(np.nan_to_num(patch, nan=np.nanmean(patch))))
            centers.append((i + TILE // 2, j + TILE // 2))
    if not tiles:
        return np.empty((0, TILE, TILE), np.float32), np.empty((0, 2), int)
    return np.stack(tiles)[..., None].squeeze(-1), np.array(centers)


# ───────────────────────────────────────────────────────────────────────────
# Augmentation (with correct angle transforms) -- used by the dataset builder
# ───────────────────────────────────────────────────────────────────────────
def augment(tile, theta_deg):
    """Yield the 8 dihedral variants (rot 0/90/180/270 x optional flip) of a
    tile with the wind-direction target transformed consistently.

    Wind direction is meteorological (deg from N, clockwise). Rotating the
    image by +90 deg rotates the in-image direction by +90 deg; a left-right
    flip maps theta -> (360 - theta); up-down flip maps theta -> (180 - theta).
    """
    out = []
    for k in range(4):
        rot = np.rot90(tile, k)
        th = (theta_deg + 90.0 * k) % 360.0
        out.append((rot, th))
        flr = np.fliplr(rot)
        out.append((flr, (360.0 - th) % 360.0))
    return out


# ───────────────────────────────────────────────────────────────────────────
# Inference wrapper
# ───────────────────────────────────────────────────────────────────────────
class ResNetDirectionRetriever:
    """Loads a trained M64RN4 and predicts an aliased direction field.

    Usage
    -----
    r = ResNetDirectionRetriever.load("models/m64rn4.keras")
    dir_grid, lat_c, lon_c = r.predict_field(sigma0, lats, lons)
    # then resolve the 180 deg ambiguity with an ERA5 prior:
    dir_grid = resolve_ambiguity(dir_grid, era5_dir_grid)
    """

    def __init__(self, model):
        self.model = model

    @classmethod
    def load(cls, path=DEFAULT_MODEL_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No trained ResNet at {path}. Train one with "
                f"train_wind_direction.py, or use the ERA5 direction prior."
            )
        import tensorflow as tf
        model = tf.keras.models.load_model(
            path, custom_objects={"aliasing_loss": aliasing_loss}, compile=False
        )
        return cls(model)

    @classmethod
    def available(cls, path=DEFAULT_MODEL_PATH):
        return os.path.exists(path)

    def predict_field(self, sigma0, lats, lons):
        """Return (dir_grid, lat_centres, lon_centres) of aliased directions
        [deg, 0-180) over the tiled image."""
        tiles, centers = tile_image(sigma0)
        if len(tiles) == 0:
            return None, None, None
        theta = self.model.predict(tiles[..., None], verbose=0).ravel()  # rad
        deg = np.rad2deg(theta) % 180.0
        rows = np.unique(centers[:, 0]); cols = np.unique(centers[:, 1])
        grid = np.full((len(rows), len(cols)), np.nan)
        r_idx = {r: i for i, r in enumerate(rows)}
        c_idx = {c: j for j, c in enumerate(cols)}
        for (r, c), d in zip(centers, deg):
            grid[r_idx[r], c_idx[c]] = d
        return grid, lats[rows], lons[cols]


def _subboxes(bounds, step=0.4):
    """Split bounds into <=step-deg sub-boxes (keeps 100 m getRegion < 1M px)."""
    min_lat, max_lat, min_lon, max_lon = bounds
    la = min_lat
    while la < max_lat - 1e-9:
        lo = min_lon
        while lo < max_lon - 1e-9:
            yield (round(la, 4), round(min(la + step, max_lat), 4),
                   round(lo, 4), round(min(lo + step, max_lon), 4))
            lo += step
        la += step


def dl_direction_on_grid(date_str, bounds, target_lats, target_lons, era5,
                         model_path=DEFAULT_MODEL_PATH):
    """End-to-end DL direction for the operational pipeline.

    Fetches high-res (100 m) sigma0 in sub-boxes (Earth Engine getRegion limit),
    runs the ResNet to get aliased directions per tile, resolves the 180 deg
    ambiguity against the ERA5 prior, and interpolates onto
    (target_lats, target_lons). Returns a direction grid [deg, 0-360) or None if
    unavailable (caller falls back to ERA5).
    """
    if not ResNetDirectionRetriever.available(model_path):
        return None
    from sar_processor import fetch_sigma0_highres
    from scipy.interpolate import RegularGridInterpolator, griddata

    retr = ResNetDirectionRetriever.load(model_path)

    # Collect scattered (lat, lon, aliased_deg) tile predictions over the AOI
    p_lat, p_lon, p_dir = [], [], []
    for sb in _subboxes(bounds):
        sigma0, lats, lons = fetch_sigma0_highres(date_str, sb, scale_m=100)
        if sigma0 is None:
            continue
        aliased, lat_c, lon_c = retr.predict_field(sigma0, lats, lons)
        if aliased is None:
            continue
        lon_m, lat_m = np.meshgrid(lon_c, lat_c)
        m = np.isfinite(aliased)
        p_lat.extend(lat_m[m]); p_lon.extend(lon_m[m]); p_dir.extend(aliased[m])
    if len(p_dir) < 3:
        return None
    p_lat = np.array(p_lat); p_lon = np.array(p_lon); p_dir = np.array(p_dir)

    # Resolve the 180 deg branch against the ERA5 prior at each tile centre
    era5_rgi = RegularGridInterpolator(
        (era5["lats"], era5["lons"]), era5["wind_dir_grid"],
        method="linear", bounds_error=False, fill_value=np.nan)
    era5_at = era5_rgi(np.column_stack([p_lat, p_lon]))
    resolved = resolve_ambiguity(p_dir, era5_at)

    # Scatter-interpolate onto the target grid via unit vectors (no angle wrap)
    u = np.sin(np.deg2rad(resolved)); v = np.cos(np.deg2rad(resolved))
    out_lon_m, out_lat_m = np.meshgrid(target_lons, target_lats)
    ui = griddata((p_lat, p_lon), u, (out_lat_m, out_lon_m), method="linear")
    vi = griddata((p_lat, p_lon), v, (out_lat_m, out_lon_m), method="linear")
    return (np.rad2deg(np.arctan2(ui, vi)) % 360.0)


def resolve_ambiguity(aliased_deg, era5_dir_deg):
    """Pick the 180-deg branch (theta or theta+180) closest to the ERA5 prior.

    This is the ONLY remaining use of ERA5 in the DL path -- to choose a sign,
    not to supply the direction. Returns full 0-360 meteorological directions.
    """
    a = np.asarray(aliased_deg, dtype=float)
    e = np.asarray(era5_dir_deg, dtype=float)
    cand1 = a % 360.0
    cand2 = (a + 180.0) % 360.0
    def circ_diff(x, y):
        d = np.abs((x - y + 180.0) % 360.0 - 180.0)
        return d
    use2 = circ_diff(cand2, e) < circ_diff(cand1, e)
    return np.where(use2, cand2, cand1)
