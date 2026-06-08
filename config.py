"""
Configuration for SAR Wind Field API.
Defines study areas (Tamil Nadu & Gujarat coasts) and processing constants.
"""

# ─── Predefined Study Areas ────────────────────────────────────────────────
STUDY_AREAS = {
    "tamil_nadu": {
        "name": "Tamil Nadu Coast",
        "description": "Southeast coast of India — Bay of Bengal",
        "min_lat": 8.0,
        "max_lat": 14.0,
        "min_lon": 77.5,
        "max_lon": 81.5,
        "default_wind_farm_zone": {
            "min_lat": 8.5,  "max_lat": 10.0,
            "min_lon": 78.0, "max_lon": 80.5,
        },
    },
    "gujarat": {
        "name": "Gujarat Coast",
        "description": "Northwest coast of India — Arabian Sea",
        "min_lat": 20.0,
        "max_lat": 24.5,
        "min_lon": 68.0,
        "max_lon": 74.0,
        "default_wind_farm_zone": {
            "min_lat": 21.0, "max_lat": 23.5,
            "min_lon": 68.5, "max_lon": 72.0,
        },
    },
}

# ─── Sentinel-1 Processing Settings ───────────────────────────────────────
S1_SETTINGS = {
    "collection": "COPERNICUS/S1_GRD",
    "instrument_mode": "IW",          # Interferometric Wide Swath
    "polarisation": "VV",             # Vertical-Vertical for CMOD5.N
    "orbit_pass": "DESCENDING",       # Descending pass typical for Indian coast
    "resolution_m": 10,               # Sentinel-1 IW GRD resolution (metres)
    "min_incidence_deg": 17.0,        # Valid CMOD5.N incidence range
    "max_incidence_deg": 50.0,
    "speckle_filter_size": 7,         # Boxcar speckle filter window size
    "edge_trim_pixels": 5,            # Erode swath border by N px (edge artifacts)
}

# ─── ERA5 Settings ──────────────────────────────────────────────────────────
# NOTE: use full ERA5 (not ERA5-Land). ERA5-Land is masked over oceans, so it
# cannot serve as a wind-direction prior or validation reference for a marine
# SAR product — it only returns coastal land values bleeding offshore.
ERA5_SETTINGS = {
    "collection": "ECMWF/ERA5/HOURLY",
    "u_band": "u_component_of_wind_10m",
    "v_band": "v_component_of_wind_10m",
    "resolution_deg": 0.25,           # ERA5 native grid ≈ 0.25°
}

# ─── CMOD5.N Model Settings ────────────────────────────────────────────────
CMOD_SETTINGS = {
    "v_min_ms": 0.2,     # Minimum retrievable wind speed
    "v_max_ms": 50.0,    # Maximum retrievable wind speed
    "p_exponent": 1.6,   # CMOD5.N power law exponent (fixed)
    # Empirical bias correction [m/s] subtracted from the retrieved wind.
    # Compensates the ~1–2 dB sigma0 calibration offset between GEE's
    # Sentinel-1 GRD and CMOD5.N. Calibrated against deep-ocean ERA5
    # (descending pass, Arabian Sea): SAR read +2.47 m/s high. Set to 0.0
    # to disable. Only applied to real SAR retrieval, never synthetic.
    "bias_correction_ms": 2.47,
}

# ─── Deep-Learning Wind Direction (ResNet, Zanchetta & Zecchetto 2020) ─────
# When enabled AND a trained model exists, wind direction is estimated from the
# SAR backscatter itself (not taken from ERA5). ERA5 is then used only to
# resolve the 180° ambiguity. Falls back to the ERA5 prior if disabled or no
# model is present. Toggle with env var USE_DL_DIRECTION=1.
import os as _os
DL_DIRECTION_SETTINGS = {
    "enabled": _os.environ.get("USE_DL_DIRECTION", "0") == "1",
    "model_path": _os.path.join(_os.path.dirname(__file__), "models", "m64rn4.keras"),
}

# ─── Default SAR sensor headings (degrees from North) ─────────────────────
SENSOR_HEADINGS = {
    "ascending":  15.0,   # Sentinel-1 ascending pass heading
    "descending": 195.0,  # Sentinel-1 descending pass heading
}

# ─── API Rate-Limiting & GEE Settings ─────────────────────────────────────
GEE_SETTINGS = {
    "max_pixels": 1_000_000,
    "default_scale_m": 1000,          # 1 km resolution for GEE export
    "search_window_days": 3,          # ±days to search for S1 scene
}

# ─── Output Grid Defaults ─────────────────────────────────────────────────
GRID_DEFAULTS = {
    "resolution_deg": 0.1,            # ~11 km at the equator
    "min_resolution_deg": 0.01,
    "max_resolution_deg": 1.0,
}
