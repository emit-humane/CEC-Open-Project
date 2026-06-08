"""
Wind field visualisation using matplotlib.

Produces quiver (arrow) plots coloured by wind speed, mimicking the
style of the reference image (ESA SNAP / operational ocean wind products).
"""

import io
import numpy as np
import matplotlib
matplotlib.use("Agg")                   # non-interactive backend for API use
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from mpl_toolkits.axes_grid1 import make_axes_locatable


# ──────────────────────────────────────────────────────────────────────────
def plot_wind_field(wind_data, title=None, save_path=None,
                    skip=2, vmin=2, vmax=14, figsize=(12, 9)):
    """
    Generate a wind field plot (quiver + speed colour map).

    Parameters
    ----------
    wind_data  : dict  – Output from WindFieldRetriever.get_wind_field()
    title      : str   – Optional plot title
    save_path  : str   – If given, save to disk instead of returning bytes
    skip       : int   – Plot every Nth arrow (reduces clutter)
    vmin, vmax : float – Colour-bar limits for wind speed [m/s]
    figsize    : tuple – Figure dimensions in inches

    Returns
    -------
    bytes  (PNG image) if save_path is None, otherwise None.
    """
    grid = wind_data["grid"]
    meta = wind_data["metadata"]

    lats = np.array(grid["lats"])
    lons = np.array(grid["lons"])
    lon_m, lat_m = np.meshgrid(lons, lats)

    # Replace None with NaN
    def _to_arr(x):
        a = np.array(x, dtype=float)
        a[a == None] = np.nan     # noqa: E711
        return a

    speed = _to_arr(grid["wind_speed_ms"])
    u     = _to_arr(grid["u_ms"])
    v     = _to_arr(grid["v_ms"])

    # ── Colour map (blue→cyan→yellow→red, matching SNAP style) ──────────
    cmap = matplotlib.colormaps.get_cmap("jet")

    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    ax.set_facecolor("#1a1a2e")     # dark ocean background
    fig.patch.set_facecolor("#1a1a2e")

    # ── Colour-filled contour for wind speed ────────────────────────────
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cf = ax.contourf(
        lon_m, lat_m, speed,
        levels=np.linspace(vmin, vmax, 64),
        cmap=cmap, norm=norm, alpha=0.85,
        extend="both",
    )

    # ── Quiver arrows ────────────────────────────────────────────────────
    sl = slice(None, None, skip)      # subsample
    q_speed = speed[sl, sl]
    q_u     = u[sl, sl]
    q_v     = v[sl, sl]
    q_lon   = lon_m[sl, sl]
    q_lat   = lat_m[sl, sl]

    # Normalise arrow lengths (all arrows same length, colour = speed)
    mag = np.sqrt(q_u**2 + q_v**2)
    mag = np.where(mag > 0, mag, 1.0)   # avoid division by zero
    q_un = q_u / mag
    q_vn = q_v / mag

    arrow_scale = max(len(lons), len(lats)) / 0.8   # keeps arrows proportional

    # Draw direction arrows in a fixed contrasting colour. Speed is already
    # encoded by the background colour map, so colouring the arrows by speed too
    # makes them blend into the field. Black arrows with a thin white halo stay
    # legible over the full blue→red range.
    qc = ax.quiver(
        q_lon, q_lat, q_un, q_vn,
        color="black",
        scale=arrow_scale,
        width=0.0028,
        headwidth=4, headlength=5,
        pivot="mid",
        edgecolor="white", linewidth=0.4,
    )

    # ── Colour bar ────────────────────────────────────────────────────────
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation="horizontal",
                        fraction=0.035, pad=0.06, aspect=50)
    cbar.set_label("wind speed (m/s)", color="white", fontsize=11)
    cbar.ax.xaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.xaxis.get_ticklabels(), color="white")

    # ── Grid lines ────────────────────────────────────────────────────────
    ax.set_xticks(np.round(np.linspace(lons.min(), lons.max(), 6), 1))
    ax.set_yticks(np.round(np.linspace(lats.min(), lats.max(), 5), 1))
    ax.tick_params(colors="white", labelsize=8)
    ax.grid(True, linewidth=0.4, linestyle="--", color="white", alpha=0.3)

    for spine in ax.spines.values():
        spine.set_edgecolor("white")

    ax.set_xlabel("Longitude (°E)", color="white", fontsize=10)
    ax.set_ylabel("Latitude (°N)",  color="white", fontsize=10)

    # ── Title ─────────────────────────────────────────────────────────────
    plot_title = title or (
        f"SAR Wind Field — {meta['acquisition_date']}\n"
        f"{meta['sentinel1_scene']}   |   {meta['orbit_pass']}"
    )
    ax.set_title(plot_title, color="white", fontsize=11, pad=8)

    # ── Statistics annotation ─────────────────────────────────────────────
    stats = meta.get("statistics", {})
    if stats:
        mean_ws = stats.get("mean_wind_speed_ms") or 0.0
        max_ws  = stats.get("max_wind_speed_ms")  or 0.0
        ann = (f"Mean: {mean_ws:.1f} m/s  "
               f"Max: {max_ws:.1f} m/s  "
               f"Valid px: {stats.get('valid_pixels', 0)}/{stats.get('total_pixels', 0)}")
        ax.text(0.01, 0.01, ann, transform=ax.transAxes,
                color="white", fontsize=7, alpha=0.8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.5))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        return None

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf.read()


# ──────────────────────────────────────────────────────────────────────────
def plot_validation_scatter(sar_speed, era5_speed, title="SAR vs ERA5 Wind Speed"):
    """
    Scatter plot for validation: SAR-retrieved vs ERA5 reference wind speed.

    Returns PNG bytes.
    """
    fig, ax = plt.subplots(figsize=(7, 6), dpi=130)

    s  = sar_speed.ravel()
    e  = era5_speed.ravel()
    ok = np.isfinite(s) & np.isfinite(e)
    s, e = s[ok], e[ok]

    if s.size == 0:
        ax.text(0.5, 0.5, "No overlapping valid pixels\n(scene footprint missed the area)",
                ha="center", va="center", transform=ax.transAxes, fontsize=11, color="firebrick")
        ax.set_title(title)
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return buf.read()

    ax.scatter(e, s, alpha=0.3, s=8, c="steelblue", rasterized=True)

    vmax_val = max(s.max(), e.max()) * 1.1
    ax.plot([0, vmax_val], [0, vmax_val], "r--", lw=1.5, label="1:1 line")

    # Stats
    if len(s) > 2:
        rmse = float(np.sqrt(np.mean((s - e)**2)))
        bias = float(np.mean(s - e))
        corr = float(np.corrcoef(e, s)[0, 1])
        ax.text(0.05, 0.88,
                f"RMSE = {rmse:.2f} m/s\nBias = {bias:+.2f} m/s\nR = {corr:.3f}",
                transform=ax.transAxes, fontsize=9,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.7))

    ax.set_xlabel("ERA5 wind speed (m/s)")
    ax.set_ylabel("SAR-CMOD5.N wind speed (m/s)")
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.set_xlim(0, vmax_val)
    ax.set_ylim(0, vmax_val)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


# ──────────────────────────────────────────────────────────────────────────
def plot_cmod5n_sensitivity(inc_deg=35.0):
    """
    Diagnostic plot: CMOD5.N sigma0 as a function of wind speed
    for various azimuth angles at a given incidence angle.

    Returns PNG bytes (useful for model validation).
    """
    from cmod5n import cmod5n_forward, sigma0_to_db

    v_arr = np.linspace(0.5, 25, 200)
    phis  = [0, 45, 90, 135, 180]
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(phis)))

    fig, ax = plt.subplots(figsize=(8, 5), dpi=120)

    for phi, col in zip(phis, colors):
        s0 = cmod5n_forward(v_arr, phi, inc_deg)
        ax.plot(v_arr, sigma0_to_db(s0), color=col, lw=2,
                label=f"φ = {phi}°")

    ax.set_xlabel("Wind speed (m/s)")
    ax.set_ylabel("σ⁰ (dB)")
    ax.set_title(f"CMOD5.N forward model  |  incidence = {inc_deg}°")
    ax.legend(title="azimuth angle", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 25)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()
