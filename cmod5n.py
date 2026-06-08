"""
CMOD5.N Geophysical Model Function (GMF) for SAR wind speed retrieval.

Reference
---------
Hersbach H. (2010). Comparison of C-band scatterometer CMOD5.N equivalent
neutral winds with ECMWF. Journal of Atmospheric and Oceanic Technology,
27(4), 721–736. doi:10.1175/2009JTECHO698.1

Physics
-------
The CMOD5.N model relates VV-polarisation sigma0 to the ocean surface wind
via three directional harmonics:

    σ0 = B0(v,θ) × [1 + B1(v,θ)·cos(φ) + tanh(B2(v,θ))·cos(2φ)]^1.6

where:
    v   = 10-m neutral-stability equivalent wind speed [m/s]
    θ   = radar incidence angle [°]
    φ   = azimuth angle between wind and radar range direction [°]
    B0  = isotropic (wind-speed dependent) backscatter level
    B1  = first-harmonic (upwind/downwind asymmetry) coefficient
    B2  = second-harmonic (upwind vs crosswind asymmetry) coefficient

Note: CMOD5.N is an update of CMOD5 normalised to equivalent-neutral winds.
"""

import numpy as np
from scipy.optimize import brentq

# ──────────────────────────────────────────────────────────────────────────
# CMOD5.N Coefficients  (Hersbach 2010, Table 1)
# C[0] is unused (1-indexed convention matching the paper)
# ──────────────────────────────────────────────────────────────────────────
CMOD5N_COEFFS = [
    0.0,       # C[0]  – padding
   -0.6878,    # C[1]
   -0.7957,    # C[2]
    0.3380,    # C[3]
   -0.1728,    # C[4]
    0.0000,    # C[5]
    0.0040,    # C[6]
    0.1103,    # C[7]
    0.0159,    # C[8]
    6.7329,    # C[9]
    2.7713,    # C[10]
   -2.2885,    # C[11]
    0.3340,    # C[12]
   -0.0892,    # C[13]
    0.0248,    # C[14]
    0.0090,    # C[15]
    0.0120,    # C[16]
    0.0000,    # C[17]
    0.0000,    # C[18]
    0.0000,    # C[19]
    0.3490,    # C[20]
    0.1150,    # C[21]
    0.0000,    # C[22]
   -0.2160,    # C[23]
    0.0000,    # C[24]
]


# ──────────────────────────────────────────────────────────────────────────
def cmod5n_forward(v, phi_deg, inc_deg):
    """
    CMOD5.N forward model: (v, φ, θ) → σ0.

    Parameters
    ----------
    v : float or ndarray
        Wind speed at 10 m in neutral stability conditions [m/s].
    phi_deg : float or ndarray
        Azimuth angle between wind direction and radar range look [°].
        Convention:  0 ° = upwind  |  90 ° = crosswind  |  180 ° = downwind
    inc_deg : float or ndarray
        Radar incidence angle [°].  Valid range: 17 – 50 °.

    Returns
    -------
    sigma0 : float or ndarray
        Normalised radar cross-section in **linear** (power) scale.
        To convert to dB: sigma0_dB = 10·log10(sigma0).
    """
    v   = np.asarray(v,       dtype=float)
    phi = np.deg2rad(np.asarray(phi_deg, dtype=float))
    inc = np.asarray(inc_deg, dtype=float)

    C  = CMOD5N_COEFFS

    # Normalised incidence angle (fi = 1 at 40 °, 0 at 0 °)
    fi = inc / 40.0

    # ── B0: isotropic backscatter ──────────────────────────────────────────
    # Log-level polynomial in fi
    a0  = C[1] + C[2] * fi                         # ≈ −1.48 at fi = 1

    # Wind-speed exponent (polynomial in fi)
    p0  = C[9] + C[10] * fi + C[11] * fi**2        # ≈  7.21 at fi = 1

    # Exponential-saturation shape (polynomial in fi)
    sig = C[12] + C[13] * fi                        # ≈  0.24 at fi = 1

    # Normalised wind speed (reference = 10 m/s)
    v_n = v / 10.0

    # B0 = 10^a0 · (v/10)^p0 · exp(−sig · v/10)
    B0  = (10.0 ** a0) * (v_n ** p0) * np.exp(-sig * v_n)
    B0  = np.maximum(B0, 1e-10)

    # ── B1: first harmonic (upwind / downwind asymmetry) ─────────────────
    b1_amp = C[3] + C[4] * fi                       # ≈  0.165 at fi = 1
    b1_vsc = C[6] + C[7] * fi                       # ≈  0.114 at fi = 1
    B1     = b1_amp * (1.0 - np.exp(-b1_vsc * v))

    # ── B2: second harmonic (upwind vs crosswind asymmetry) ───────────────
    b2_amp = C[21]                                   # = 0.115
    b2_dec = np.abs(C[23])                           # = 0.216
    B2     = b2_amp * v * np.exp(-b2_dec * v)

    # ── σ0: direction-modulated sigma0 ────────────────────────────────────
    sigma0 = B0 * (1.0 + B1 * np.cos(phi)
                       + np.tanh(B2) * np.cos(2.0 * phi)) ** 1.6

    return np.maximum(sigma0, 1e-10)


# ──────────────────────────────────────────────────────────────────────────
def sigma0_to_db(sigma0_linear):
    """Convert sigma0 from linear to dB scale."""
    return 10.0 * np.log10(np.maximum(sigma0_linear, 1e-10))


def sigma0_from_db(sigma0_db):
    """Convert sigma0 from dB scale to linear scale."""
    return 10.0 ** (sigma0_db / 10.0)


# ──────────────────────────────────────────────────────────────────────────
def cmod5n_inverse(sigma0, phi_deg, inc_deg, v_min=0.2, v_max=50.0):
    """
    CMOD5.N inversion: (σ0, φ, θ) → v   using Brent's root-finding method.

    Parameters
    ----------
    sigma0 : float
        NRCS in linear scale (scalar).
    phi_deg : float
        Azimuth angle [°].
    inc_deg : float
        Incidence angle [°].
    v_min, v_max : float
        Bracketing search range for wind speed [m/s].

    Returns
    -------
    wind_speed : float
        Retrieved wind speed [m/s].
    """
    def residual(v):
        return cmod5n_forward(v, phi_deg, inc_deg) - sigma0

    r_lo = residual(v_min)
    r_hi = residual(v_max)

    # Both same sign → sigma0 outside the model's range → clamp to boundary
    if r_lo * r_hi > 0:
        return v_min if abs(r_lo) < abs(r_hi) else v_max

    try:
        return brentq(residual, v_min, v_max, xtol=0.05, maxiter=150)
    except Exception:
        # Fallback: geometric mean
        return float(np.sqrt(v_min * v_max))


# ──────────────────────────────────────────────────────────────────────────
def retrieve_wind_speed_grid(sigma0_grid, phi_grid, inc_grid,
                             bias_correction_ms=0.0, v_min=0.2):
    """
    Vectorised CMOD5.N inversion over a 2-D grid.

    Parameters
    ----------
    sigma0_grid : ndarray (n_lat, n_lon)
        NRCS values in **linear** scale.
    phi_grid : ndarray (n_lat, n_lon)
        Azimuth angles [°] between wind and radar range direction.
    inc_grid : ndarray (n_lat, n_lon)
        Incidence angles [°].
    bias_correction_ms : float
        Empirical offset [m/s] subtracted from every retrieved wind speed to
        compensate the sigma0 calibration bias (see config.CMOD_SETTINGS).
        Result is clipped at *v_min*. Default 0.0 (no correction) so synthetic
        retrieval stays self-consistent.
    v_min : float
        Floor applied after bias correction [m/s].

    Returns
    -------
    wind_speed : ndarray (n_lat, n_lon)
        Retrieved wind speed [m/s], NaN where retrieval is invalid.
    """
    n_lat, n_lon = sigma0_grid.shape
    wind_speed = np.full((n_lat, n_lon), np.nan)

    for i in range(n_lat):
        for j in range(n_lon):
            s0  = sigma0_grid[i, j]
            phi = phi_grid[i, j]
            inc = inc_grid[i, j]

            # Only retrieve where all inputs are valid and inc is in CMOD5.N range
            if (np.isfinite(s0) and s0 > 0
                    and np.isfinite(phi)
                    and np.isfinite(inc)
                    and 17.0 <= inc <= 50.0):
                v = cmod5n_inverse(s0, phi, inc)
                if bias_correction_ms:
                    v = max(v - bias_correction_ms, v_min)
                wind_speed[i, j] = v

    return wind_speed


# ──────────────────────────────────────────────────────────────────────────
def compute_phi(wind_dir_met_deg, sensor_heading_deg=195.0):
    """
    Compute the CMOD5.N azimuth angle φ from meteorological wind direction
    and the SAR sensor heading.

    Parameters
    ----------
    wind_dir_met_deg : float or ndarray
        Meteorological wind direction [°from N, clockwise].
        e.g. 270 ° = wind coming **from** the west (blowing eastward).
    sensor_heading_deg : float
        SAR platform flight heading [°from N].
        Sentinel-1 ascending ≈ 15 °, descending ≈ 195 °.

    Returns
    -------
    phi_deg : float or ndarray
        Azimuth angle for CMOD5.N [°].
    """
    # SAR range direction (right-looking): 90° clockwise from flight heading
    look_dir = (sensor_heading_deg + 90.0) % 360.0

    # "Wind-to" direction (direction wind is blowing TOWARD)
    wind_to = (wind_dir_met_deg + 180.0) % 360.0

    phi_deg = (wind_to - look_dir) % 360.0
    return phi_deg


# ──────────────────────────────────────────────────────────────────────────
def wind_speed_dir_to_uv(speed, direction_deg):
    """
    Convert wind speed + meteorological direction to U (east) / V (north) components.

    Parameters
    ----------
    speed : float or ndarray
        Wind speed [m/s].
    direction_deg : float or ndarray
        Meteorological wind direction [°from N, clockwise].

    Returns
    -------
    u, v : float or ndarray
        Eastward and northward wind components [m/s].
    """
    rad = np.deg2rad(direction_deg)
    # Met convention: direction = FROM which the wind blows
    u = -speed * np.sin(rad)   # eastward component
    v = -speed * np.cos(rad)   # northward component
    return u, v
